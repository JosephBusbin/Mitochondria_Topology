#!/usr/bin/env python3
"""
Counts and locates the mitochondria of one recording in every frame, with the method S2 (s2.py).

  python tda/count_objects.py --label no1 --list recordings.tsv --out DIR [--compare STAGE4_WORK_DIR]

  1. Measure the camera's hot pixels and noise once, around the calmest frame, so that counts do not depend on it
  2. Find the objects of each frame, and their places with the drift removed
  3. Look which objects are there again in the next frame. This shows how repeatable the objects are

--list has one line per recording: label, image and pipeline folder, separated by tabs. --compare does the same with the objects
of the pipeline's default method S0; their label images are looked for in that folder. It has to be a run with METHOD: S0.

Writes no1.json (a line for each frame and for each pair of frames, and the settings) and no1_objects.csv (every object: place in um,
volume). Finished frames are kept in no1.part/, so a stopped job goes on where it was.
"""

# ------------------------------------------------------------------ settings you can tune
CONTRAST_BLUR_PX = 0.7      # blur for measuring the contrast only. If you change it, DIM_COUNTS in report.py means something else
# ---------------------------------------------------------------------------------------

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import recording as recording_module
import s2
from matching import centres, found_again
from recording import NOISE_FRAMES, FrameReader, Recording, read_drift
from s2_recording import hot_pixels_and_noise
from settings import use_settings
from tiff_io import read_tiff


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True)
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare", type=Path, metavar="STAGE4_WORK_DIR")
    args = parser.parse_args()
    lines = [line.split("\t") for line in args.list.read_text().splitlines()]
    _, movie, folder = next((line[:3] for line in lines if line[0] == args.label), (None, None, None))
    if movie is None:
        raise SystemExit(f"[ERROR] {args.label} is not in {args.list}")
    recording = Recording(movie, folder)
    pipeline = pipeline_labels(recording, args.compare) if args.compare else None

    about = {"label": args.label, "movie": recording.name, "folder": folder, "compared_with": str(pipeline or ""), "code": code_version(),
             "settings": use_settings({}, s2, recording_module)}
    frames, objects = count_all(recording, pipeline, args.out / f"{args.label}.part", about)
    methods = ("S2", "S0") if pipeline else ("S2",)
    result = {**about, "interval_s": recording.interval_s, "voxel_um": recording.voxel_um.tolist(), "n_frames": recording.n_frames,
              "cell_um3": recording.cell_um3, "calm_frame": recording.calm_frame(), "jump_frames": np.flatnonzero(recording.jumps).tolist(),
              "frames": frames, "pairs": [pair for m in methods for pair in compare_frames(m, objects, recording)]}
    with open(args.out / f"{args.label}_objects.csv", "w", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["method", "t", "z_um", "y_um", "x_um", "volume_um3"])
        table.writerows([method, t, *(f"{v:.4f}" for v in numbers)] for method, t, *numbers in objects)
    write_whole(args.out / f"{args.label}.json", json.dumps(result, indent=1))
    counts = [f["objects"] for f in frames if f["method"] == "S2"]
    print(f"{args.label}: {recording.n_frames} frames, S2 finds {np.median(counts):.0f} objects per frame (median)")


def count_all(recording, pipeline, folder, about):
    """(a line per method and frame, a line per object), in blocks of frames that are saved as soon as they are done."""
    folder.mkdir(parents=True, exist_ok=True)
    version = hashlib.sha256((json.dumps(about, sort_keys=True) + recording_state(recording, pipeline)).encode()).hexdigest()
    hot = noise = None
    frames, objects = [], []
    for first in range(0, recording.n_frames, NOISE_FRAMES):
        saved = folder / f"{first:04d}.json"
        block = json.loads(saved.read_text()) if saved.exists() else {}
        if block.get("version") != version:
            if noise is None:
                hot, noise = hot_pixels_and_noise(recording)
            block = {"version": version, **count_block(recording, pipeline, first, hot, noise)}
            write_whole(saved, json.dumps(block))
            print(f"  frames {first} to {min(first + NOISE_FRAMES, recording.n_frames) - 1} of {recording.n_frames}", flush=True)
        frames += block["frames"]
        objects += block["objects"]
    in_order = lambda row: (row[0] != "S2", row[1])
    return sorted(frames, key=lambda f: in_order((f["method"], f["t"]))), sorted(objects, key=in_order)


def count_block(recording, pipeline, first, hot, noise):
    around = recording.around(first + NOISE_FRAMES // 2)
    part = recording.load(around, hot)
    block = {"frames": [], "objects": []}
    for t in range(first, min(first + NOISE_FRAMES, recording.n_frames)):
        raw, cell = part.raw[t - around[0]], part.cells[t - around[0]]
        labels = s2.find_objects(raw, cell, noise, recording.voxel_um)
        places = (brightest(labels, s2.clean_image(raw, recording.voxel_um[2])) + part.corner + recording.drift[t]) * recording.voxel_um
        found = [("S2", labels, places)]
        if pipeline:
            labels = numbered(FrameReader(pipeline).read(t))
            found.append(("S0", labels, (centres(labels) + recording.crop) * recording.voxel_um))
        for method, labels, places in found:
            line = {"method": method, "t": t, "objects": len(places), "per_100um3": 100 * len(places) / recording.cell_um3, "spacing_um": spacing(places)}
            if method == "S2":
                line["contrast"] = contrast(raw, labels)
            block["frames"].append(line)
            volumes = np.bincount(labels.ravel())[1:] * recording.voxel_um.prod()
            block["objects"] += [[method, t, *map(float, place), float(volume)] for place, volume in zip(places, volumes)]
    return block


def compare_frames(method, objects, recording):
    """How many objects of each frame are there again in the next. Without frames where the alignment failed."""
    places = {t: [] for t in range(recording.n_frames)}
    for name, t, z, y, x, _ in objects:
        if name == method:
            places[t].append((z, y, x))
    pairs = []
    for t in range(recording.n_frames - 1):
        if places[t] and not recording.jumps[t] and not recording.jumps[t + 1]:
            found, by_chance = found_again(np.array(places[t]), np.array(places[t + 1]).reshape(-1, 3))
            pairs.append({"method": method, "t": t, "found": found, "by_chance": by_chance})
    return pairs


# ---------------------------------------------------------------- measuring objects

def brightest(labels, image):
    """(n, 3) the brightest voxel of each object. Steadier than the middle, which moves when a neighbour touches."""
    return np.array(ndimage.maximum_position(image, labels, range(1, labels.max() + 1))).reshape(-1, 3)


def contrast(raw, labels):
    """Median over the objects: counts of the brightest point above the surroundings (3 to 6 pixels around, without other objects)."""
    smooth = ndimage.gaussian_filter(raw, (0, CONTRAST_BLUR_PX, CONTRAST_BLUR_PX))
    values = []
    for number, (depth, *sides) in enumerate(ndimage.find_objects(labels), start=1):
        box = (depth, *(slice(max(side.start - 6, 0), side.stop + 6) for side in sides))
        own = labels[box] == number
        around = (labels[box] == 0) & ~ndimage.binary_dilation(own, np.ones((1, 5, 5)))
        if around.any():
            values.append(smooth[box][own].max() - np.median(smooth[box][around]))
    return float(np.median(values)) if values else float("nan")


def spacing(places):
    """Median distance from an object to its nearest neighbour."""
    return float(np.median(cKDTree(places).query(places, k=2)[0][:, 1])) if len(places) > 1 else float("nan")


def numbered(labels):
    """Numbers 1, 2, 3 ... without gaps."""
    return np.unique(np.append(0, labels), return_inverse=True)[1][1:].reshape(labels.shape)


# ---------------------------------------------------------------- files

def pipeline_labels(recording, folder, method="S0"):
    """The pipeline's label image, if it was made with this method and the same cell mask and drift."""
    found = [path for path in folder.rglob("*_mito_labels.tif") if path.name == f"{recording.name}_mito_labels.tif"]
    if len(found) != 1:
        raise SystemExit(f"[ERROR] {len(found)} label images of {recording.name} in {folder}")
    check_method(found[0], method)
    mask, drift = (f"{recording.name}_{ending}" for ending in ("cell_mask.tif", "drift_shifts.csv"))
    for file, same in ((mask, np.array_equal(read_tiff(found[0].parent / mask, axes="ZYX")[0] > 0, recording.mask)),
                       (drift, np.array_equal(read_drift(found[0].parent / drift), recording.drift))):
        if not same:
            raise SystemExit(f"[ERROR] {found[0].parent} was made with another {file}")
    return found[0]


def check_method(labels, method):
    """Records without a method are from before Stage 4 had a choice, so S0."""
    record = json.loads(labels.with_name(labels.name.replace("_mito_labels.tif", "_provenance.json")).read_text())
    used = record.get("stage4_segmentation_metrics", {}).get("method", "S0")
    if used != method:
        raise SystemExit(f"[ERROR] {labels} was made with {used}, not {method}. Set METHOD in the config of the run")


def recording_state(recording, pipeline):
    """Changes when the mask, the drift or the pipeline's labels change."""
    labels = pipeline.stat() if pipeline else None
    return hashlib.sha256(np.packbits(recording.mask).tobytes() + recording.drift.tobytes()).hexdigest() + (f"{labels.st_size} {labels.st_mtime_ns}" if labels else "")


def code_version():
    git = lambda *args: subprocess.run(["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "HEAD") + (" with changes" if git("status", "--porcelain", "--untracked-files=no") else "")


def write_whole(path, text):
    """The file is either complete or not there at all."""
    unfinished = path.with_suffix(".unfinished")
    unfinished.write_text(text)
    os.replace(unfinished, path)


if __name__ == "__main__":
    sys.exit(main())
