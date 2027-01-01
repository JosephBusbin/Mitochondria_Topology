#!/usr/bin/env python3
"""
Split mitochondria that touch each other (Stage 4B).

ilastik marks which voxels are mitochondria, but neighbours that touch come out as one region.
This script cuts such a region into single mitochondria:

  1. Build a height map: high in the bright middle of a mitochondrion, low at its edge.
  2. Put one seed on each peak.
  3. Flood from the seeds. Where two floods meet is the border between two mitochondria.

If the previous frame is given, it is used to stop an object from flickering between one and two.
"""

# ------------------------------------------------------------------ settings you can tune
SEED_SPACING_XY_UM = 0.4    # seeds closer than this count as one mitochondrion; smaller = more splitting
SEED_SPACING_Z_UM = 1.0     # the same along z
SEED_PROMINENCE_UM = 0.05   # how far a peak must rise above the dip beside it; larger = less splitting

# Only used together with the previous frame:
SPLIT_STRICTNESS = 2.0      # to split what was one object, a peak must be this many times more prominent
MERGE_BRIGHTNESS = 0.95     # merge two old objects if their border is at least this bright (share of the dimmer peak)
BORDER_PERCENTILE = 90      # which brightness of the border is compared
MIN_OVERLAP_VOXELS = 3      # an old object must share this many voxels to count as present
# ---------------------------------------------------------------------------------------

from itertools import combinations

import numpy as np
from scipy import ndimage
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

SMOOTHING_PX = (0.5, 1.0, 1.0)  # z, y, x


def split_touching(foreground, image, voxel_um, previous=None):
    """
    Give every mitochondrion in one frame its own number (0 = background).

    foreground : 3D True/False array, True where ilastik sees mitochondria
    image      : 3D brightness, same shape
    voxel_um   : voxel size (z, y, x) in um
    previous   : numbered objects of the frame before, or None
    """
    if not foreground.any():
        return np.zeros(foreground.shape, np.int32)

    smooth = ndimage.gaussian_filter(image.astype(np.float32), SMOOTHING_PX)
    height = height_map(foreground, smooth, voxel_um)
    reach = seed_reach(voxel_um)
    seeds = find_seeds(height, foreground, SEED_PROMINENCE_UM, reach)

    if previous is None or not previous.any():
        labels = watershed(-height, seeds, mask=foreground)
    else:
        seeds, kept_apart = seeds_from_previous(seeds, height, foreground, previous, reach)
        labels = watershed(-height, seeds, mask=foreground)
        for box, ids in kept_apart:
            merge_without_dip(labels[box], smooth[box], ids)

    return number_leftovers(labels.astype(np.int32), foreground)


def height_map(foreground, smooth, voxel_um):
    """Distance to the edge in um, scaled by brightness (x 0.5 when dark, x 1 at the brightest voxel)."""
    distance = ndimage.distance_transform_edt(foreground, sampling=voxel_um)
    brightness = smooth / max(1e-6, float(smooth[foreground].max()))
    return (distance * (0.5 + 0.5 * brightness)).astype(np.float32)


def seed_reach(voxel_um):
    """Ellipsoid of half the seed spacing: two seeds grown by it join if they are closer than the spacing."""
    dz, dy, dx = voxel_um
    rz = round(0.5 * SEED_SPACING_Z_UM / dz)
    ry = max(1, round(0.5 * SEED_SPACING_XY_UM / dy))
    rx = max(1, round(0.5 * SEED_SPACING_XY_UM / dx))
    z, y, x = np.ogrid[-rz:rz + 1, -ry:ry + 1, -rx:rx + 1]
    return (z / max(rz, 0.5)) ** 2 + (y / ry) ** 2 + (x / rx) ** 2 <= 1


def find_seeds(height, region, prominence_um, reach):
    """Numbered seeds: the peaks inside `region`, with peaks that lie too close together joined."""
    inside = np.where(region, height, 0).astype(np.float32)
    peaks = h_maxima(inside, prominence_um).astype(bool) & region
    seeds, _ = ndimage.label(ndimage.binary_dilation(peaks, reach) & region)
    return seeds


def seeds_from_previous(seeds, height, foreground, previous, reach):
    """
    Choose the seeds of each connected region with the help of the frame before:
      - it was several objects, now fewer seeds : use the old objects as seeds (checked again after flooding)
      - it was one object, now several seeds    : look again, more strictly
      - anything else                           : keep this frame's own seeds
    Returns the seeds, and for each region of the first kind its box and seed numbers.
    """
    regions, _ = ndimage.label(foreground)
    chosen = np.zeros_like(seeds)
    kept_apart = []
    count = 0

    for number, box in enumerate(ndimage.find_objects(regions), start=1):
        box = grow_box(box, foreground.shape)       # one empty voxel around, so the region's edge is a real edge
        region = regions[box] == number
        old_ids, sizes = np.unique(previous[box][region], return_counts=True)
        old_ids = old_ids[(old_ids > 0) & (sizes >= MIN_OVERLAP_VOXELS)]
        new_seeds = np.where(region, seeds[box], 0)
        n_new = len(np.unique(new_seeds[new_seeds > 0]))

        several_became_fewer = len(old_ids) >= 2 and n_new < len(old_ids)
        if several_became_fewer:
            new_seeds = np.where(region & np.isin(previous[box], old_ids), previous[box], 0)
        elif len(old_ids) == 1 and n_new > 1:
            new_seeds = find_seeds(height[box], region, SPLIT_STRICTNESS * SEED_PROMINENCE_UM, reach)

        first = count + 1
        for seed in np.unique(new_seeds[new_seeds > 0]):
            count += 1
            chosen[box][new_seeds == seed] = count
        if several_became_fewer:
            kept_apart.append((box, list(range(first, count + 1))))

    return chosen, kept_apart


def merge_without_dip(labels, smooth, ids):
    """Join old neighbours again, in place, if the image shows no dark gap between them."""
    def no_dip(a, b):
        in_a, in_b = labels == a, labels == b
        border = (ndimage.binary_dilation(in_a) & in_b) | (ndimage.binary_dilation(in_b) & in_a)
        if not border.any():
            return False
        dimmer_peak = min(smooth[in_a].max(), smooth[in_b].max())
        return np.percentile(smooth[border], BORDER_PERCENTILE) >= MERGE_BRIGHTNESS * dimmer_peak

    # A merged object has new borders, so start over after every merge.
    while pair := next((p for p in combinations(ids, 2) if no_dip(*p)), None):
        labels[labels == pair[1]] = pair[0]
        ids.remove(pair[1])


def number_leftovers(labels, foreground):
    """Tiny or flat regions get no seed. Give them their own number, so that nothing is lost."""
    missed = foreground & (labels == 0)
    extra, _ = ndimage.label(missed)
    labels[missed] = extra[missed] + labels.max()
    return labels


def grow_box(box, shape):
    """The box with one voxel added on each side, where the image allows it."""
    return tuple(slice(max(0, s.start - 1), min(n, s.stop + 1)) for s, n in zip(box, shape))
