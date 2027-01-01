#!/usr/bin/env python3
"""
Find the outline of the cell (Stage 3).

  1. Average all frames, blur, and subtract the wide glow around the cell.
  2. Threshold. For a mask made from the mitochondria, close the gaps between them.
  3. Keep the largest connected piece, or the pieces chosen by eye in config/cell_mask_choices.csv.
  4. Fill holes, and cut the recording to the cell plus a margin.

To choose pieces by eye, make pictures with tda/mask_pieces.py.
"""

# ------------------------------------------------------------------ settings you can tune
GLOW_XY_UM = 5.0            # width of the glow that is subtracted; 0 = do not subtract
GLOW_Z_UM = 3.0
CELL_SMOOTHING_PX = (1.0, 2.0, 2.0)     # blur (z, y, x) for a mask from the cell channel
MITO_SMOOTHING_UM = 1.0     # blur for a mask from the mitochondria; larger = smoother outline
MITO_CLOSING_UM = 3.0       # and gaps up to twice this are closed; larger = fewer pieces, but neighbours may join

MIN_CELL_UM3 = 300.0        # a piece counts as a cell if it is at least this large ...
MIN_CELL_SHARE = 0.10       # ... and at least this share of the largest piece
CROP_MARGIN_XY_UM = 5.0     # kept around the cell
CROP_MARGIN_Z_UM = 2.0

# When is the cell channel unusable, so that the mitochondria are used instead?
MANY_PIECES = 3             # if its mask has at least this many cell-sized pieces ...
SMALL_KEPT_SHARE = 0.6      # ... and the largest is less than this share of them
# ---------------------------------------------------------------------------------------

import cv2
import numpy as np
from scipy import ndimage


def find_cell(average, voxel_um, from_mito, keep=None, join=None):
    """
    average   : time average of the aligned frames (Z, Y, X)
    voxel_um  : voxel size (z, y, x) in um
    from_mito : True if the average shows the mitochondria, False if it shows the filled cell
    keep, join: {piece number: volume in um3}, chosen by eye. `keep` replaces the largest piece, `join` is added to it
    Returns the mask, and a report about the pieces for the provenance file.
    """
    pieces, count = find_pieces(average, voxel_um, from_mito)
    volumes = np.bincount(pieces.ravel(), minlength=2) * float(np.prod(voxel_um))
    volumes[0] = 0                                          # number 0 is the background
    kept = choose_pieces(volumes, count, keep or {}, join or {})
    mask = ndimage.binary_fill_holes(np.isin(pieces, kept) if count else pieces > 0)
    return mask, describe(volumes, count, kept[0], keep, join)


def find_pieces(average, voxel_um, from_mito):
    """Connected pieces of everything that is brighter than its surroundings, and how many there are."""
    voxel_um = np.array(voxel_um)
    smooth = ndimage.gaussian_filter(average, MITO_SMOOTHING_UM / voxel_um if from_mito else CELL_SMOOTHING_PX)
    if GLOW_XY_UM > 0:
        glow = ndimage.gaussian_filter(average, np.array([GLOW_Z_UM, GLOW_XY_UM, GLOW_XY_UM]) / voxel_um)
        smooth = np.maximum(smooth - glow, 0)

    # The triangle method finds a threshold low enough for the dim process, but needs 8-bit numbers
    low, high = float(smooth.min()), float(smooth.max())
    grey = ((smooth - low) / max(1e-5, high - low) * 255).astype(np.uint8)
    threshold, _ = cv2.threshold(grey.reshape(-1, grey.shape[-1]), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
    bright = grey > max(1, int(threshold))
    if from_mito and MITO_CLOSING_UM > 0:
        bright = close_gaps(bright, voxel_um)
    return ndimage.label(bright)


def close_gaps(bright, voxel_um):
    radius = [max(least, round(float(MITO_CLOSING_UM / size))) for least, size in zip((0, 1, 1), voxel_um)]
    z, y, x = np.ogrid[tuple(slice(-r, r + 1) for r in radius)]
    ball = (z / max(radius[0], 0.5)) ** 2 + (y / radius[1]) ** 2 + (x / radius[2]) ** 2 <= 1
    # Closing eats into anything near the border of the image, so work on a larger one
    larger = np.pad(bright, [(r, r) for r in radius])
    return ndimage.binary_closing(larger, ball)[tuple(slice(r, r + n) for r, n in zip(radius, bright.shape))]


def choose_pieces(volumes, count, keep, join):
    """The numbers of the pieces that make up the cell, the main one first."""
    if len(keep) > 1:
        raise ValueError(f"keep_piece: name one piece, not {sorted(keep)}. Use join_pieces for the others")
    largest = int(volumes.argmax())
    chosen = [largest]
    for column, wanted in (("keep_piece", keep), ("join_pieces", join)):
        for number, um3 in wanted.items():
            found = volumes[number] if 0 < number <= count else 0.0
            # The volume shows whether the number still means the piece that was seen in the picture
            if number in chosen or abs(found - um3) > 0.02 * um3:
                raise ValueError(f"{column}: piece {number} should have {um3:.1f} um3 and not be the main piece, but it has "
                                 f"{found:.1f} um3 (largest piece: {largest}). Look at the pieces again")
            chosen = [number] if column == "keep_piece" else [*chosen, number]
    return chosen


def describe(volumes, count, main, keep, join):
    """How many cells may be in view, and how much of them was kept."""
    cells = np.sort(volumes[(volumes >= MIN_CELL_UM3) & (volumes >= MIN_CELL_SHARE * volumes.max())])[::-1]
    share = lambda total: round(float(volumes[main] / total), 4) if total else 0.0
    report = {
        "n_cell_components": len(cells),
        "n_raw_components": count,
        "component_volumes_um3": [round(float(v), 1) for v in cells[:8]],
        "kept_fraction_of_mask_volume": share(volumes.sum()),
        "kept_fraction_of_cell_components": share(cells.sum()) if len(cells) else 0.0,
    }
    if keep:
        report["kept_piece"] = {str(n): float(v) for n, v in keep.items()}
    if join:
        report["joined_pieces"] = {str(n): float(v) for n, v in join.items()}
    return report


def is_broken_up(report):
    """True if the mask from the cell channel is not one filled cell: the channel probably shows something else."""
    return report["n_cell_components"] >= MANY_PIECES and report["kept_fraction_of_cell_components"] < SMALL_KEPT_SHARE


def crop_box(mask, voxel_um):
    """The part of the image that holds the cell plus a margin; all of it if there is no cell."""
    if not mask.any():
        return tuple(slice(0, n) for n in mask.shape)
    box = []
    for axis, (margin_um, least) in enumerate(((CROP_MARGIN_Z_UM, 1), (CROP_MARGIN_XY_UM, 2), (CROP_MARGIN_XY_UM, 2))):
        margin = max(least, round(margin_um / voxel_um[axis]))
        filled = np.flatnonzero(mask.any(axis=tuple(a for a in range(3) if a != axis)))
        box.append(slice(max(0, int(filled[0]) - margin), min(mask.shape[axis], int(filled[-1]) + margin + 1)))
    return tuple(box)
