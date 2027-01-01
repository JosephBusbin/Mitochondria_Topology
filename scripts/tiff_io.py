#!/usr/bin/env python3
"""
Read and write TIFF images with their pixel sizes.

    image, info = read_tiff(path, axes="TCZYX")
    write_tiff(path, image, {"dx_um": 0.16, "dy_um": 0.16, "dz_um": 1.0, "dt_s": 11.7}, axes="TZYX")

Axes: T time, C channel, Z slice, Y and X pixels. `info` holds the axes and the calibration, always in um and
seconds: PhysicalSizeX, PhysicalSizeY, PhysicalSizeZ, TimeIncrement. What the file does not say is listed in "_warnings".

Files are written so that Fiji and ilastik open them with the right pixel size, and under a temporary name first,
so that a stopped job never leaves half a file.
"""

import json
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import tifffile

BIGGEST_NORMAL_TIFF = 3.5 * 1024 ** 3   # bytes; larger files need the BigTIFF format
IMAGEJ_AXES = "TZCYX"                   # Fiji's own format allows only this order ...
IMAGEJ_TYPES = ("uint8", "uint16", "float32")  # ... and these number types

TO_UM = {"um": 1, "µm": 1, "μm": 1, "micron": 1, "microns": 1, "pm": 1e-6, "Å": 1e-4, "A": 1e-4, "nm": 1e-3,
         "mm": 1e3, "cm": 1e4, "m": 1e6}
TO_SECONDS = {"s": 1, "sec": 1, "ms": 1e-3, "µs": 1e-6, "us": 1e-6, "min": 60, "h": 3600}
CALIBRATION = {"PhysicalSizeX": "dx_um", "PhysicalSizeY": "dy_um", "PhysicalSizeZ": "dz_um", "TimeIncrement": "dt_s"}


def read_tiff(path, axes=None):
    """The image and its info. With `axes` the image is put into that order; missing axes get length 1."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"TIFF file not found: {path}")
    with tifffile.TiffFile(path) as tif:
        image = tif.asarray()
        found = tif.series[0].axes
        info, problems = read_calibration(tif)

    if len(found) != image.ndim or not set(found) <= set("TCZYX"):
        found = "TCZYX"[-image.ndim:] if image.ndim != 4 else "TZYX"
    if axes:
        image, found = reorder_axes(image, found, axes), axes
    info["axes"] = found
    problems += [f"{key} missing from {path.name}" for key in CALIBRATION if key not in info]
    if problems:
        info["_warnings"] = problems
    return image, info


def write_tiff(path, image, metadata=None, axes=None, compression=None):
    """
    Write an image. The name decides the format: *.ome.tif is OME-TIFF, any other name is Fiji's format where
    that is possible, else a plain TIFF that keeps axes and calibration in its description.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    axes = axes or ("TCZYX"[-image.ndim:] if image.ndim != 4 else "TZYX")
    known = known_calibration(metadata or {})
    big = image.nbytes >= BIGGEST_NORMAL_TIFF
    options = {"compression": compression, "photometric": "minisblack"}  # else 3 slices would be taken for red, green, blue

    if path.name.lower().endswith((".ome.tif", ".ome.tiff")):
        units = {f"{key}Unit": "s" if key == "TimeIncrement" else "µm" for key in known}
        options.update(ome=True, bigtiff=big, metadata={"axes": axes, **known, **units})
    elif not big and image.dtype.name in IMAGEJ_TYPES and set(axes) <= set(IMAGEJ_AXES):
        order = "".join(a for a in IMAGEJ_AXES if a in axes)
        image = reorder_axes(image, axes, order)
        options.update(imagej=True, metadata={"axes": order, **imagej_calibration(known)})
        if "PhysicalSizeX" in known:
            options["resolution"] = (1 / known["PhysicalSizeX"], 1 / known["PhysicalSizeY"])
    else:
        options.update(ome=False, bigtiff=big, metadata={"axes": axes, **known})

    handle, temporary = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp.tif", dir=path.parent)
    os.close(handle)
    try:
        tifffile.imwrite(temporary, np.ascontiguousarray(image), **options)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def reorder_axes(image, have, want):
    """Bring the axes into the wanted order. An axis can only be dropped if its length is 1."""
    for axis in have:
        if axis not in want:
            place = have.index(axis)
            if image.shape[place] != 1:
                raise ValueError(f"cannot drop axis {axis} (length {image.shape[place]}) to get from {have} to {want}")
            image, have = np.squeeze(image, place), have.replace(axis, "")
    for axis in want:
        if axis not in have:
            image, have = image[np.newaxis], axis + have
    return image.transpose([have.index(axis) for axis in want])


def read_calibration(tif):
    """Calibration from wherever the file keeps it: OME header, Fiji header, or our own plain TIFFs."""
    if tif.ome_metadata:
        return parse_ome(tif.ome_metadata)
    if tif.imagej_metadata:
        return parse_imagej(tif.imagej_metadata, tif.pages[0].tags), []
    try:
        return known_calibration(json.loads(tif.pages[0].description)), []
    except (ValueError, AttributeError):
        return {}, []


def parse_ome(xml):
    """Returns (calibration, problems)."""
    try:
        pixels = ET.fromstring(clean_ome_xml(xml)).find(".//Pixels")
    except ET.ParseError as error:
        return {}, [f"OME header cannot be read ({error})"]
    if pixels is None:
        return {}, []

    info, problems = {}, []
    for key in CALIBRATION:
        if key in pixels.attrib:
            unit = pixels.get(f"{key}Unit")
            value = convert(pixels.get(key), unit, TO_SECONDS if key == "TimeIncrement" else TO_UM)
            if value is None:
                problems.append(f"{key}={pixels.get(key)} has an unknown unit '{unit}'")
            else:
                info[key] = value
    if "TimeIncrement" not in info:
        interval = mean_interval(pixels.findall("Plane"))
        if interval is not None:
            info["TimeIncrement"] = interval
    return info, problems


def mean_interval(planes):
    """SlideBook files often give a time for every plane instead of the time between frames."""
    first_time = {}
    for plane in planes:
        seconds = convert(plane.get("DeltaT"), plane.get("DeltaTUnit"), TO_SECONDS)
        if plane.get("TheT") and seconds is not None:
            first_time.setdefault(int(plane.get("TheT")), seconds)
    if len(first_time) < 2:
        return None
    times = [first_time[t] for t in sorted(first_time)]
    return round(sum(b - a for a, b in zip(times, times[1:])) / (len(times) - 1), 4)


def parse_imagej(header, tags):
    """Fiji files. Without a length unit the sizes are in pixels, so they are not used."""
    unit = str(header.get("unit", "")).strip()
    info = {"TimeIncrement": convert(header.get("finterval"), header.get("tunit") or "s", TO_SECONDS)}
    if unit in TO_UM:
        info["PhysicalSizeZ"] = convert(header.get("spacing"), unit, TO_UM)
        for key, tag in (("PhysicalSizeX", "XResolution"), ("PhysicalSizeY", "YResolution")):
            pixels, per_units = tags[tag].value if tag in tags else (0, 0)
            if pixels and per_units:
                info[key] = round(per_units / pixels * TO_UM[unit], 6)
    return {key: value for key, value in info.items() if value and value > 0}


def imagej_calibration(known):
    names = {"PhysicalSizeZ": "spacing", "TimeIncrement": "finterval"}
    header = {names[key]: value for key, value in known.items() if key in names}
    if any(key.startswith("PhysicalSize") for key in known):
        header["unit"] = "um"
    return header


def known_calibration(values):
    """Accepts our own names (dx_um ...) and the OME names; returns OME names, positive numbers only."""
    known = {}
    for ome_name, our_name in CALIBRATION.items():
        value = values.get(our_name, values.get(ome_name))
        if value is not None and float(value) > 0:
            known[ome_name] = float(value)
    return known


def clean_ome_xml(xml):
    """Drop namespaces, which Python's XML reader would otherwise put into every tag name."""
    return re.sub(r'\s\w+:\w+="[^"]*"', "", re.sub(r"<OME[^>]*>", "<OME>", xml, count=1))


def convert(value, unit, table):
    """The number in um or seconds; None if it is missing or its unit is unknown."""
    try:
        return float(value) * (table[unit.strip()] if unit else 1)
    except (TypeError, ValueError, KeyError):
        return None
