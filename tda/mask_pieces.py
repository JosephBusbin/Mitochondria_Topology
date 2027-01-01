#!/usr/bin/env python3
"""
Pictures for deciding by eye which pieces of the cell mask belong to one cell.

Stage 3 keeps the largest piece of the mask (scripts/cell_mask.py). This draws all cell-sized pieces from three sides:
green = kept, orange = dropped. To change the choice, add a line to config/cell_mask_choices.csv with the piece's
number and its volume, as printed here: keep_piece = 4@1655 (instead of the largest), join_pieces = 59@625 (added to it).

  python tda/mask_pieces.py --label no1 --list recordings.tsv --out DIR
"""

# ------------------------------------------------------------------ settings you can tune
PIXELS_PER_UM = 4.0         # size of the picture
SMOOTHING_UM = 1.0          # blur of the image shown (the mask is not affected)
SCALE_BAR_UM = 20
# ---------------------------------------------------------------------------------------

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cell_mask  # noqa: E402
from tiff_io import read_tiff  # noqa: E402

GREEN, ORANGE, WHITE, BLACK = (44, 160, 44), (14, 127, 255), (255, 255, 255), (0, 0, 0)
GAP, HEADER = 12, 50        # pixels between the views and for the title


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True)
    parser.add_argument("--list", type=Path, required=True, help="one line per recording: label, image, pipeline folder, separated by tabs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    movie, folder = next(line.split("\t")[1:3] for line in args.list.read_text().splitlines() if line.startswith(f"{args.label}\t"))
    record = json.loads(next(Path(folder).glob("*_provenance.json")).read_text())
    voxel_um = np.array([record["calibration"][k] for k in ("dz_um", "dy_um", "dx_um")])
    drift = np.loadtxt(next(Path(folder).glob("*_drift_shifts.csv")), delimiter=",", skiprows=1, usecols=(3, 2, 1), ndmin=2)
    raw, _ = read_tiff(movie, axes="TCZYX")
    average = aligned_average(raw, record["channel_mapping"]["channel_mito"] - 1, drift)
    del raw

    pieces, _ = cell_mask.find_pieces(average, voxel_um, from_mito=True)
    volumes = np.bincount(pieces.ravel()) * voxel_um.prod()
    volumes[0] = 0
    kept = int(volumes.argmax())
    cells = np.flatnonzero((volumes >= cell_mask.MIN_CELL_UM3) & (volumes >= cell_mask.MIN_CELL_SHARE * volumes[kept]))
    others = [int(n) for n in cells if n != kept]

    args.out.mkdir(parents=True, exist_ok=True)
    title = f"{args.label}: green {kept} = kept, orange = dropped (brightness on a log scale)"
    cv2.imwrite(str(args.out / f"{args.label}.png"), three_views(ndimage.gaussian_filter(average, SMOOTHING_UM / voxel_um), pieces, kept, others, voxel_um, title))
    print(args.label, "kept", f"{kept}@{volumes[kept]:.1f}", "dropped", " ".join(f"{n}@{volumes[n]:.1f}" for n in others) or "none")
    return 0


def aligned_average(raw, channel, drift):
    """Time average after undoing the drift, one frame at a time to save memory."""
    total = np.zeros(raw.shape[2:])
    for frame, shift in zip(raw[:, channel], drift):
        total += ndimage.shift(frame.astype(np.float32), shift, order=1, mode="nearest") if (np.abs(shift) > 1e-3).any() else frame
    return (total / len(raw)).astype(np.float32)


def three_views(image, pieces, kept, others, voxel_um, title):
    """The brightest value along each direction, with the outlines of the pieces, all at the same scale."""
    light = np.log1p(np.maximum(image - np.median(image), 0))   # log, so that dim parts of the cell can be seen too
    light = light / max(float(np.percentile(light, 99.95)), 1e-9)
    dz, dy, dx = voxel_um
    front = one_view(light, pieces, kept, others, 0, False, (dy, dx), "front: x across, y down")
    side = one_view(light, pieces, kept, others, 2, True, (dy, dz), "side: z across, y down")
    top = one_view(light, pieces, kept, others, 1, False, (dz, dx), "top: x across, z down")

    below, right = HEADER + front.shape[0] + GAP, front.shape[1] + GAP
    sheet = np.zeros((below + top.shape[0], right + side.shape[1], 3), np.uint8)
    sheet[HEADER:HEADER + front.shape[0], :front.shape[1]] = front
    sheet[HEADER:HEADER + side.shape[0], right:] = side
    sheet[below:, :top.shape[1]] = top
    write(sheet, title, (8, 32), 0.7)
    x, y = right + 10, sheet.shape[0] - 30
    cv2.line(sheet, (x, y), (x + int(SCALE_BAR_UM * PIXELS_PER_UM), y), WHITE, 4)
    write(sheet, f"{SCALE_BAR_UM} um", (x, y - 10))
    return sheet


def one_view(light, pieces, kept, others, axis, turned, um_per_pixel, name):
    flat = light.max(axis=axis)
    flat = flat.T if turned else flat
    size = tuple(round(n * um * PIXELS_PER_UM) for n, um in zip(flat.shape, um_per_pixel))[::-1]
    grey = (np.clip(flat, 0, 1) * 255).astype(np.uint8)
    view = cv2.cvtColor(cv2.resize(grey, size), cv2.COLOR_GRAY2BGR)
    for number in [*others, kept]:
        shape = (pieces == number).any(axis=axis)
        shape = cv2.resize((shape.T if turned else shape).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        colour = GREEN if number == kept else ORANGE
        cv2.drawContours(view, cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, colour, 2)
        row, column = (int(v.mean()) for v in np.nonzero(shape))
        write(view, str(number), (column, row), 0.9, BLACK, 5)      # dark rim, readable on any background
        write(view, str(number), (column, row), 0.9, colour, 2)
    write(view, name, (8, 24))
    return view


def write(picture, text, place, size=0.6, colour=WHITE, width=1):
    cv2.putText(picture, text, place, cv2.FONT_HERSHEY_SIMPLEX, size, colour, width, cv2.LINE_AA)


if __name__ == "__main__":
    sys.exit(main())
