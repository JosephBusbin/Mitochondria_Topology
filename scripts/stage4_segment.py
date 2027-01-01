#!/usr/bin/env python3
"""
Stage 4: find the mitochondria in every frame.

  1. ilastik, a trained classifier, gives each voxel a probability of being part of a mitochondrion.
  2. Voxels above a threshold are the foreground. If they fill most of the cell, the classifier is wrong and the stage stops.
  3. The foreground is split where mitochondria touch (split_touching.py). Objects that ilastik doubts or that are too small are
     dropped, and the rest are numbered 1, 2, 3 ... in every frame.

With METHOD = "S2", step 3 is replaced: peaks that stand out from the noise of the original recording are the mitochondria, and
ilastik only has a vote in how far each one reaches (tda/s2_recording.py). For dim recordings, where S0 finds many small pieces.

Reads from the work folder:  <movie>_mito_norm.tif, <movie>_cell_mask.tif, <movie>_provenance.json   (made by Stage 3)
Writes to the work folder:   <movie>_Probabilities.tif, <movie>_mito_labels.tif

  python scripts/stage4_segment.py --config pipeline_config.yaml --movie-id MOVIE --work-dir DIR
"""

# ------------------------------------------------------------------ settings you can tune
METHOD = "S0"                           # "S0" = ilastik's foreground, split where mitochondria touch; "S2" = peaks above the noise
CLASSIFIER = "bestman_mito_2d_v4.ilp"   # trained ilastik project, in the models folder
MITO_CLASS = 0                          # which of the classifier's classes is "mitochondria"
FOREGROUND_PROBABILITY = 0.5            # a voxel is foreground above this; higher = fewer and thinner objects
MIN_OBJECT_PROBABILITY = 0.5            # S0 only: drop an object if its mean probability is below this
MIN_VOLUME_UM3 = 0.10                   # S0 only: drop smaller objects (about 3 voxels in our recordings)
MAX_FOREGROUND_SHARE = 0.5              # stop if more of the cell than this is foreground
ILASTIK_MEMORY_SHARE = 0.6              # share of the job's memory that ilastik may use
# How to split touching mitochondria: see the top of split_touching.py. Settings of S2: s2.py and outlines.py in tda/
# ---------------------------------------------------------------------------------------

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import split_touching
from settings import load_config, use_settings
from tiff_io import read_tiff, write_tiff

EXIT_BAD_CLASSIFIER = 5     # the job script does not retry this one
BOX_MARGIN = (1, 16, 16)    # voxels kept around the foreground (z, y, x), so that smoothing sees its surroundings


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--movie-id", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    used = use_settings(config, sys.modules[__name__], split_touching)
    if METHOD not in ("S0", "S2"):
        sys.exit(f"[ERROR] METHOD is {METHOD!r}, not S0 or S2")
    if METHOD == "S2":
        sys.path.append(str(Path(__file__).resolve().parents[1] / "tda"))
        import align_frames
        import outlines
        import recording
        import s2
        import s2_recording
        used.update(use_settings(config, s2, outlines, recording, s2_recording, align_frames))
    file = lambda ending: args.work_dir / f"{args.movie_id}_{ending}"

    record = json.loads(file("provenance.json").read_text())
    size = record["calibration"]
    voxel_um = (size["dz_um"], size["dy_um"], size["dx_um"])
    image, _ = read_tiff(file("mito_norm.tif"), axes="TZYX")
    cell = read_tiff(file("cell_mask.tif"), axes="ZYX")[0] > 0

    probability = run_ilastik(file("mito_norm.tif"), config["paths"], image.shape)
    write_tiff(file("Probabilities.tif"), probability, size)

    share = foreground_share(probability, cell)
    print(f"[{args.movie_id}] {share:.1%} of the cell is foreground (limit {MAX_FOREGROUND_SHARE:.0%})")
    record.setdefault("settings", {}).update(used)
    record["stage4a_foreground_fraction_of_cell"] = round(share, 4)
    if share > MAX_FOREGROUND_SHARE:
        record["stage4_status"] = "FAIL_IMPLAUSIBLE_FOREGROUND"
        file("provenance.json").write_text(json.dumps(record, indent=2))
        print("[ERROR] The classifier calls most of the cell mitochondria. Train it again, with background strokes "
              "inside the cell and between mitochondria.", file=sys.stderr)
        return EXIT_BAD_CLASSIFIER

    rest = {}
    if METHOD == "S2":
        labels, rest_px = s2_recording.find_objects(record["input_path"], args.work_dir, probability)
        rest = {"rest_zyx_px": rest_px.round(4).tolist()}
    else:
        labels = find_objects(image, probability, voxel_um)
    write_tiff(file("mito_labels.tif"), labels, size, compression="zlib")

    counts = [int(frame.max()) for frame in labels]
    record["stage4_segmentation_metrics"] = {
        "method": METHOD,
        "ilastik_model": CLASSIFIER,
        "mean_instances_per_frame": round(float(np.mean(counts)), 1),
        "total_instances_across_time": sum(counts),
        **rest,
    }
    file("provenance.json").write_text(json.dumps(record, indent=2))
    print(f"[{args.movie_id}] Stage 4 done: {np.mean(counts):.1f} objects per frame")
    return 0


def run_ilastik(image_path, paths, shape):
    """Probability of "mitochondria" for every voxel (T, Z, Y, X)."""
    project = Path(paths["models_dir"]) / CLASSIFIER
    if not is_ilastik_project(project):
        sys.exit(f"[ERROR] No valid ilastik project at {project} (missing, empty or damaged)")

    # ilastik 1.4.2 takes its limits only from the environment, not as options
    limits = {"LAZYFLOW_THREADS": os.environ.get("SLURM_CPUS_PER_TASK", "4"),
              "LAZYFLOW_TOTAL_RAM_MB": str(max(2000, int(int(os.environ.get("SLURM_MEM_PER_NODE", 8192)) * ILASTIK_MEMORY_SHARE)))}
    exported = image_path.with_name(image_path.name.replace("_mito_norm.tif", "_ilastik.npy"))
    result = subprocess.run([
        paths["ilastik_bin"], "--headless", f"--project={project}", "--export_source=Probabilities",
        "--output_format=numpy",        # the only export without loss that can hold all five axes
        "--output_axis_order=tzyxc", "--export_dtype=float32", f"--output_filename_format={exported}", str(image_path),
    ], env={**os.environ, **limits}, capture_output=True, text=True)
    if result.returncode != 0 or not exported.exists():
        sys.exit(f"[ERROR] ilastik failed (exit {result.returncode}):\n{result.stderr.strip()}")

    try:
        classes = np.load(exported, mmap_mode="r")
        if classes.ndim != 5 or classes.shape[:4] != shape:
            sys.exit(f"[ERROR] ilastik's answer has the shape {classes.shape}, but the image {shape}")
        return np.array(classes[..., MITO_CLASS], np.float32)
    finally:
        exported.unlink()


def is_ilastik_project(path):
    """An ilastik project is an HDF5 file. An interrupted upload is often empty."""
    try:
        with open(path, "rb") as f:
            return f.read(8) == b"\x89HDF\r\n\x1a\n"
    except OSError:
        return False


def foreground_share(probability, cell):
    """Share of the cell that is foreground, median over the frames."""
    if not cell.any():
        return 0.0
    return float(np.median([(frame[cell] > FOREGROUND_PROBABILITY).mean() for frame in probability]))


def find_objects(image, probability, voxel_um):
    """Numbered mitochondria for every frame (0 = background)."""
    min_voxels = max(2, round(MIN_VOLUME_UM3 / float(np.prod(voxel_um))))
    labels = np.zeros(image.shape, np.uint16)
    previous = None
    for t in range(len(image)):
        foreground = probability[t] > FOREGROUND_PROBABILITY
        if foreground.any():
            box = box_around(foreground)
            objects = split_touching.split_touching(foreground[box], image[t][box], voxel_um,
                                                    None if previous is None else previous[box])
            objects = drop_doubtful(objects, probability[t][box])
            labels[t][box] = drop_small(objects, min_voxels)
            previous = labels[t]
        print(f"  frame {t + 1}/{len(image)}: {labels[t].max()} objects")
    return labels


def box_around(foreground):
    """The part of the frame that holds all the foreground, plus a margin. Working on it alone saves time."""
    box = []
    for axis, margin in enumerate(BOX_MARGIN):
        others = tuple(a for a in range(3) if a != axis)
        filled = np.flatnonzero(foreground.any(axis=others))
        box.append(slice(max(0, filled[0] - margin), filled[-1] + 1 + margin))
    return tuple(box)


def drop_doubtful(labels, probability):
    """Remove objects whose mean probability is too low."""
    voxels = np.bincount(labels.ravel())
    mean = np.bincount(labels.ravel(), weights=probability.ravel()) / np.maximum(voxels, 1)
    keep = mean >= MIN_OBJECT_PROBABILITY
    keep[0] = False
    return np.where(keep[labels], labels, 0)


def drop_small(labels, min_voxels):
    """Remove objects with too few voxels and number the rest 1, 2, 3 ..."""
    keep = np.bincount(labels.ravel()) >= min_voxels
    keep[0] = False
    new_number = np.where(keep, np.cumsum(keep), 0).astype(np.uint16)
    return new_number[labels]


if __name__ == "__main__":
    sys.exit(main())
