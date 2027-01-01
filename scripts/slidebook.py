#!/usr/bin/env python3
"""
Reads SlideBook files (.sld, .sldy) with two Bio-Formats programs: showinf lists what is inside, bfconvert extracts a recording.
SlideBook files are only read, never changed. Needs only Python itself, and also runs on Windows.

Both programs, Java and the SlideBook reader made by 3i (in the variable BF_CP) must be on the path. The activation file made by
setup_hpc_env.bash or setup_lab_windows.ps1 takes care of that.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

COMPRESSION = "LZW"                 # for the extracted images; nothing is lost. Also possible: Deflate, Uncompressed
USUAL_MITO_COLOR = "green"          # of the mitochondria, if the file name does not say which protein was used

TO_UM = {"m": 1e6, "cm": 1e4, "mm": 1e3, "um": 1.0, "µm": 1.0, "μm": 1.0, "micron": 1.0, "microns": 1.0, "nm": 1e-3, "Å": 1e-4, "A": 1e-4, "pm": 1e-6}
TO_SECONDS = {"h": 3600.0, "min": 60.0, "s": 1.0, "sec": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6}
COLOR_WORDS = {     # in the name of a channel; the first colour with a match counts
    "far_red": ("far red", "farred", "far_red", "cy5", "647", "irfp"),
    "green": ("gfp", "fitc", "emerald", "venus", "yfp", "citrine", "green", "488", "cy2"),
    "red": ("rfp", "cherry", "tomato", "dsred", "scarlet", "cy3", "tritc", "texas", "txred", "mkate", "mruby", "red", "568", "594"),
    "blue": ("dapi", "hoechst", "bfp", "cfp", "blue", "cerulean", "turquoise", "405"),
}


class Unreadable(Exception):
    """showinf could not read a file."""


class BioFormats:
    def __init__(self, work_dir):
        """work_dir: a folder to throw away. 3i's reader writes a log of several megabytes wherever it is started."""
        ending = ".bat" if sys.platform.startswith("win") else ""
        self.work_dir = work_dir
        self.showinf, self.bfconvert = shutil.which("showinf" + ending), shutil.which("bfconvert" + ending)
        self.reader = os.environ.get("BF_CP", "")
        if not self.showinf or not self.bfconvert or "SlideBook" not in self.reader:
            raise SystemExit("[ERROR] Bio-Formats or its SlideBook reader was not found. Load the tools first (activate_mito4d.sh or .ps1).")
        self.version = next((line.strip() for line in self.run(self.showinf, "-version")[1].splitlines() if "Version" in line), "unknown")

    def run(self, *command):
        done = subprocess.run([str(c) for c in command], capture_output=True, cwd=self.work_dir)
        return done.returncode, done.stdout.decode("utf-8", errors="replace"), done.stderr.decode("utf-8", errors="replace")

    def list_recordings(self, sld):
        """One dictionary for each recording in the file."""
        code, xml, errors = self.run(self.showinf, "-nopix", "-omexml-only", sld)
        if code or "<OME" not in xml:
            raise Unreadable(errors.strip() or xml.strip())
        return read_ome_xml(xml[xml.index("<OME"):])

    def extract(self, sld, index, target):
        """Returns the error message, or nothing if it worked."""
        # Written to a new folder first, so that two jobs cannot meet and an image under its final name is always complete. The name stays the same
        # because it is also written inside the file.
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".unfinished_{target.name.removesuffix('.ome.tif')}_", dir=target.parent) as folder:
            unfinished = Path(folder) / target.name
            code, _, errors = self.run(self.bfconvert, "-series", index, "-compression", COMPRESSION, "-overwrite", sld, unfinished)
            if code or not unfinished.exists():
                return errors.strip() or f"bfconvert stopped with code {code}"
            with open(unfinished, "rb+") as f:
                os.fsync(f.fileno())    # else the file server may give it a later date, and Stage 3 would run again for nothing
            os.replace(unfinished, target)
        return ""


# ---------------------------------------------------------------- what is inside a file

def read_ome_xml(xml):
    xml = re.sub(r"<OME[^>]*>", "<OME>", xml, count=1)          # without namespaces the names below stay short
    xml = re.sub(r'\s\w+:\w+="[^"]*"', "", xml)
    recordings = []
    for index, image in enumerate(ET.fromstring(xml).findall(".//Image")):
        pixels = image.find("Pixels")
        if pixels is None:
            continue
        size = {axis: int(pixels.get(f"Size{axis}", 1)) for axis in "XYZCT"}
        kind = pixels.get("Type", "uint16")
        bits = int(pixels.get("SignificantBits", 16 if "16" in kind else 8))
        x, y, z = (number(pixels, f"PhysicalSize{axis}", TO_UM, "um") for axis in "XYZ")
        step = number(pixels, "TimeIncrement", TO_SECONDS, "s")
        if step is None:
            step = step_from_planes(pixels)
        channels = [read_channel(channel) for channel in pixels.findall("Channel")]
        recordings.append({
            "series_index": index, "series_name": image.get("Name", f"Series_{index}"),
            "size_x": size["X"], "size_y": size["Y"], "size_z": size["Z"], "size_c": size["C"], "size_t": size["T"],
            "pixel_type": kind, "bits_per_pixel": bits,
            "phys_size_x_um": x, "phys_size_y_um": y, "phys_size_z_um": z, "time_interval_s": step,
            "estimated_uncompressed_gb": round(size["X"] * size["Y"] * size["Z"] * size["C"] * size["T"] * max(1, (bits + 7) // 8) / 1024 ** 3, 4),
            "calibration_complete": all(v is not None and v > 0 for v in (x, y, z, step)),
            "channel_names": "|".join(c["name"] for c in channels), "channel_colors": "|".join(c["color"] for c in channels),
            "channel_emission_nm": joined(c["emission"] for c in channels), "channel_excitation_nm": joined(c["excitation"] for c in channels),
        })
    return recordings


def number(element, name, units, usual_unit, digits=4):
    """An attribute in um or seconds. SlideBook mixes units: pixel sizes in nm or um, times mostly in ms."""
    try:
        return round(float(element.get(name)) * units[(element.get(f"{name}Unit") or usual_unit).strip()], digits)
    except (TypeError, ValueError, KeyError):       # missing, not a number, or an unknown unit
        return None


def step_from_planes(pixels):
    """The mean time between frames, from the time stamps of the slices."""
    times = {}
    for plane in pixels.findall("Plane"):
        time = number(plane, "DeltaT", TO_SECONDS, "s", digits=9)
        if time is not None and (plane.get("TheT") or "").isdigit():
            times.setdefault(int(plane.get("TheT")), time)
    return round((times[max(times)] - times[min(times)]) / (len(times) - 1), 3) if len(times) > 1 else None


def read_channel(channel):
    name = channel.get("Name", "")
    emission, excitation = (number(channel, f"{what}Wavelength", {u: f * 1000 for u, f in TO_UM.items()}, "nm", digits=1) for what in ("Emission", "Excitation"))
    return {"name": name.replace("|", "/"), "color": channel_color(name, emission, excitation, channel.get("Fluor", "")),
            "emission": emission, "excitation": excitation}


def joined(wavelengths):
    text = "|".join("" if w is None else f"{w:g}" for w in wavelengths)
    return text if text.strip("|") else ""


def channel_color(name, emission=None, excitation=None, protein=""):
    """From the wavelengths, else from the name. SlideBook names channels after their laser, such as "488"."""
    laser = re.search(r"(?<!\d)[3-7]\d\d(?!\d)", name)
    if emission:
        limits, wavelength = (490, 560, 640), emission
    elif excitation or laser:
        limits, wavelength = (460, 525, 620), excitation or float(laser[0])
    else:
        text = f"{protein} {name}".lower()
        return next((color for color, words in COLOR_WORDS.items() if any(word in text for word in words)), "unknown")
    return next((color for color, limit in zip(("blue", "green", "red"), limits) if wavelength < limit), "far_red")


def guess_channels(colors, mito_color):
    """
    Which channel shows the mitochondria and which the cell: ("mito=1;cell=2", how sure). Channels count from 1.
      agree            the protein is known, and exactly one channel has its colour
      assumed_green    the protein is not known, and exactly one channel is green, as usual in the lab
      conflict         no channel or several channels fit: a person has to decide
      unknown          no channel has a known colour
      single_channel   there is nothing to choose
    """
    if len(colors) < 2:
        return "", "single_channel"
    if set(colors) == {"unknown"}:
        return "", "unknown"
    known = mito_color in COLOR_WORDS
    wanted = mito_color if known else USUAL_MITO_COLOR
    others = [i for i, color in enumerate(colors, start=1) if color not in (wanted, "unknown")]
    if colors.count(wanted) != 1 or not others:
        return "", "conflict"
    partner = {"green": "red", "red": "green"}.get(wanted)
    cell = next((i for i in others if colors[i - 1] == partner), others[0])
    return f"mito={colors.index(wanted) + 1};cell={cell}", "agree" if known else "assumed_green"


# ---------------------------------------------------------------- files

def write_channel_file(recording, image):
    """MOVIE.channels.json, from which Stage 3 learns the channels."""
    roles = dict(part.split("=") for part in recording["channel_roles_guess"].split(";") if part)
    split = lambda text: text.split("|") if text else []
    target = image.with_name(image.name.removesuffix(".ome.tif") + ".channels.json")
    unfinished = target.with_name(f"{target.name}.{os.getpid()}.new")
    unfinished.write_text(json.dumps({
        "sld_path": recording["sld_path"], "series_index": recording["series_index"],
        "channel_names": split(recording["channel_names"]), "channel_colors": split(recording["channel_colors"]),
        "mito_label": recording["mito_label"], "mito_fp": recording["mito_fp"], "mito_color": recording["mito_color"],
        "channel_mito": int(roles["mito"]) if roles else None, "channel_cell": int(roles["cell"]) if roles else None,
        "confidence": recording["channel_assignment_confidence"],
    }, indent=2), encoding="utf-8")
    os.replace(unfinished, target)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
