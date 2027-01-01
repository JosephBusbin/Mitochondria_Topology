#!/usr/bin/env python3
"""
Print the numbers that show whether each stage did its job on one recording. Nothing is changed.

  Stage 3   how much of the cell holds signal, and the drift
  Stage 4   foreground, and number and size of the objects, frame by frame
  Stage 5   how far objects moved between frames against the limits, length of the tracks, and places in the cell

  python scripts/quality_report.py --work-dir WORK/FOLDER/MOVIE --movie-id MOVIE [--stages 3,4,5]

It loads the images (up to several GB), so run it on a compute node.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from tiff_io import read_tiff

LARGE_UM3 = 5.0             # objects above this may be several mitochondria in one


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--movie-id", required=True)
    parser.add_argument("--stages", default="3,4,5")
    args = parser.parse_args()
    file = lambda ending: args.work_dir / f"{args.movie_id}_{ending}"
    record = json.loads(file("provenance.json").read_text())
    if "settings" not in record:
        sys.exit(f"[ERROR] {args.movie_id} was made before the settings were recorded. Run it again to get this report")
    print(f"{args.movie_id}\nsizes: {record['calibration']}")
    for stage, report in (("3", report_stage3), ("4", report_stage4), ("5", report_stage5)):
        if stage in args.stages.split(","):
            report(file, record)
    return 0


def report_stage3(file, record):
    print("\nSTAGE 3: preparation")
    image = read_tiff(file("mito_norm.tif"), axes="TZYX")[0]
    cell = read_tiff(file("cell_mask.tif"), axes="ZYX")[0] > 0
    print(f"image (T, Z, Y, X): {image.shape}; the cell fills {cell.mean():.1%} of it; result: {record['stage3_preprocessing_metrics']['qc_status']}")
    print("frame | signal in the cell % | outside % | median and 99th percentile in the cell")
    for t, frame in enumerate(image):
        inside = frame[cell]
        middle, bright = np.percentile(inside[inside > 0], [50, 99]) if inside.any() else (0, 0)
        print(f"  {t:3d} | {100 * (inside > 0).mean():6.2f} | {100 * (frame[~cell] > 0).mean():6.2f} | {middle:8.0f} {bright:8.0f}")
    print("drift from the first frame in um:", " ".join(f"{float(row['total_drift_um']):.2f}" for row in read_table(file("drift_shifts.csv"))))


def report_stage4(file, record):
    threshold = record["settings"]["stage4_segment"]["FOREGROUND_PROBABILITY"]
    print("\nSTAGE 4: mitochondria")
    probability, labels, image = (read_tiff(file(name), axes="TZYX")[0] for name in ("Probabilities.tif", "mito_labels.tif", "mito_norm.tif"))
    cell = read_tiff(file("cell_mask.tif"), axes="ZYX")[0] > 0
    voxel_um3 = np.prod([record["calibration"][k] for k in ("dx_um", "dy_um", "dz_um")])
    print(f"frame | foreground (P > {threshold}) in the cell % | outside % | objects | median um3 | largest um3 | objects without signal")
    volumes = []
    for t, frame in enumerate(labels):
        foreground = probability[t] > threshold
        voxels = np.bincount(frame.ravel())[1:]
        light = np.bincount(frame.ravel(), weights=image[t].ravel())[1:]
        volume = voxels[voxels > 0] * voxel_um3
        volumes.append(volume)
        print(f"  {t:3d} | {100 * foreground[cell].mean():6.2f} | {100 * foreground[~cell].mean():6.2f} | {len(volume):5d} | "
              f"{np.median(volume) if len(volume) else 0:7.3f} | {volume.max(initial=0):7.1f} | {(light[voxels > 0] == 0).sum():4d}")
    volumes = np.concatenate(volumes)
    print(f"volume in um3: {spread(volumes)}\nobjects above {LARGE_UM3:g} um3: {(volumes > LARGE_UM3).sum()} of {len(volumes)}")


def report_stage5(file, record):
    print("\nSTAGE 5: tracks and places")
    spots, links, tracks, placed = (read_table(file(f"{name}.csv")) for name in ("spots", "edges", "tracks", "snt_mitolandscape_tracks"))
    if not tracks:
        print("no tracks")
        return
    limits = record["settings"]["stage5a_track"]
    for kind, name, limit in (("FRAME_LINK", "from frame to frame", "MAX_LINK_UM"), ("GAP_CLOSE", "over gaps", "MAX_GAP_UM")):
        moved = [float(link["DISPLACEMENT"]) for link in links if link["EVENT_TYPE"] == kind]
        print(f"moved {name}, um: {spread(moved)} (limit {limits[limit]})")
    print(f"tracks: {len(tracks)}, with {len(spots)} spots; spots per track: {spread([int(t['NUMBER_SPOTS']) for t in tracks])}")
    print(f"mean speed of a track, um/s: {spread([float(t['TRACK_MEAN_SPEED']) for t in tracks])}")
    print(f"distance from the cell body, um: {spread([float(s['geodesic_soma_dist_um']) for s in placed])}")
    for column in ("compartment_name", "morphology_class", "transport_state"):
        print(f"{column}: " + ", ".join(f"{name} {count}" for name, count in Counter(s[column] for s in placed).most_common()))


def spread(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not values.size:
        return "none"
    low, middle, high = np.percentile(values, [5, 50, 95])
    return f"median {middle:.3g}, 5% below {low:.3g}, 5% above {high:.3g}, largest {values.max():.3g} (n = {values.size})"


def read_table(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    sys.exit(main())
