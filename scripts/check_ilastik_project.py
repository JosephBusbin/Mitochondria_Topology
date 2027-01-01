#!/usr/bin/env python3
"""
Checks a trained ilastik project (.ilp) before the pipeline uses it. Must end with READY.

An earlier classifier was trained with only 31 marked voxels and took 99% of the cell for mitochondria. This check looks for that and
for the other usual mistakes: wrong ilastik version, labels in the wrong order, project saved without its trained classifier.

ilastik brings a Python with everything needed:
  $MITO_TOOLS_DIR/ilastik/bin/python scripts/check_ilastik_project.py CLASSIFIER.ilp [--cell-mask MOVIE_cell_mask.tif]

--cell-mask is the cell mask (Stage 3) of the recording that was used for training. With it, the check also counts how much background
was marked inside the cell. Without such marks the classifier learns that the whole cell is mitochondria.
"""

import argparse
import sys

import h5py
import numpy as np

ILASTIK_VERSION = "1.4.2"               # the version on the cluster
MIN_MITO_VOXELS = 150                   # marked as mitochondria
MIN_BACKGROUND_VOXELS = 300
MIN_BACKGROUND_IN_CELL = 0.30           # share of the background marks that lie inside the cell

MITO, BACKGROUND = 1, 2                 # numbers of the labels


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project")
    parser.add_argument("--cell-mask")
    args = parser.parse_args()
    with h5py.File(args.project, "r") as project:
        results = check(project, args.cell_mask)
    for level, message in results:
        print(f"[{level}] {message}")
    failed, warned = (sum(level == wanted for level, _ in results) for wanted in ("FAIL", "WARN"))
    print(f"{'NOT READY' if failed else 'READY'} ({failed} FAIL, {warned} WARN)")
    return 1 if failed else 0


def check(project, cell_mask=None):
    """[(PASS, WARN or FAIL, what was checked)]"""
    results = []
    report = lambda good, message, otherwise="FAIL": results.append(("PASS" if good else otherwise, message))
    training = project["PixelClassification"]

    version, workflow = text(project["ilastikVersion"][()]), text(project["workflowName"][()])
    report(version == ILASTIK_VERSION, f"ilastik version {version}, needed: {ILASTIK_VERSION}")
    report(workflow == "Pixel Classification", f"workflow: {workflow}")
    names = [text(name) for name in training["LabelNames"][()]]
    report([n[:4].lower() for n in names[:2]] == ["mito", "back"], f"labels {names}, needed: Mitochondria, then Background")
    report("ClassifierForests" in training, "trained classifier in the file (if not: switch on Live Update, wait, save again)")
    if "FeatureSelections/ComputeIn2d" in project:
        report(np.all(project["FeatureSelections/ComputeIn2d"][()]), "features in 2D (slices are too far apart for 3D)", "WARN")
    for lane, about in project["Input Data/infos"].items():
        if "Raw Data" in about:
            report(text(about["Raw Data/location"][()]) == "ProjectInternal", f"images of {lane} are stored in the project", "WARN")

    mito, background = marks(training["LabelSets"], MITO), marks(training["LabelSets"], BACKGROUND)
    report(len(mito) >= MIN_MITO_VOXELS, f"{len(mito)} voxels marked as mitochondria, needed: {MIN_MITO_VOXELS}")
    report(len(background) >= MIN_BACKGROUND_VOXELS, f"{len(background)} voxels marked as background, needed: {MIN_BACKGROUND_VOXELS}")
    if cell_mask:
        import tifffile
        mask = tifffile.imread(cell_mask) > 0
        inside = [all(v < n for v, n in zip(place, mask.shape)) and mask[tuple(place)] for place in background]
        share = np.mean(inside) if inside else 0
        report(share >= MIN_BACKGROUND_IN_CELL, f"{share:.0%} of the background marks lie inside the cell, needed: {MIN_BACKGROUND_IN_CELL:.0%}")
    else:
        report(False, "background marks inside the cell were not counted (give --cell-mask)", "WARN")
    return results


def marks(label_sets, label):
    """(z, y, x) of all voxels with this label. ilastik stores them in blocks, each with its place such as [0:1,3:9,120:180,95:160,0:1]."""
    found = [np.empty((0, 3), int)]
    for lane in label_sets.values():
        for block in lane.values():
            starts = [int(part.split(":")[0]) for part in text(block.attrs["blockSlice"]).strip("[]").split(",")]
            found.append((np.argwhere(block[()] == label) + starts)[:, -4:-1])      # the last axis is the channel
    return np.concatenate(found)


def text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


if __name__ == "__main__":
    sys.exit(main())
