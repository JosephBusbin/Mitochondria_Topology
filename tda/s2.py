"""
S2: finds mitochondria as peaks that stand out more than noise does. How it was chosen and tested: docs/topology_report.md.

  1. clean_image      even out the camera noise, blur slightly, and remove everything wider than a mitochondrion (haze)
  2. find_peaks       all peaks inside the cell, and how far each stands out from its surroundings (merge_tree.py)
  3. lowest_height    keep the peaks that are higher than noise would make them. The noise is measured in the same recording,
                      outside the cell (measure_noise)
  4. grow_objects     each peak grows downhill until it meets a neighbour, or until it is too dim compared with its peak
  5.                  drop objects that are too small

Images are (z, y, x).
"""

# ------------------------------------------------------------------ settings you can tune
FALSE_SHARE = 0.2           # accepted share of false objects among all objects. Larger = more objects, also more false ones
CUT = 0.7                   # an object ends where it has fallen to this share of its peak's brightness. Larger = smaller objects
SMALLEST_UM3 = 0.10         # smaller objects are dropped; the same limit as in the pipeline (Stage 4)
BLUR_PX = 1.0               # against noise from pixel to pixel. Larger = more dim mitochondria, but more false objects in bright haze
HAZE_UM = 1.0               # light that is wider than this radius is haze

# Camera: measured in these recordings. Measure again for another microscope
CAMERA_GAIN = 1.13          # counts per photon
CAMERA_ZERO = 96.5          # counts without light

# Measuring the noise
OUTSIDE_UM = 1.5            # only voxels at least this far from the cell
NOISE_IMAGES = 10           # noise images to make. More = steadier but slower
SLOW_CHANGE_PX = 15.0       # changes between frames that are wider than this are moving haze or fading, not noise
# ---------------------------------------------------------------------------------------

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from merge_tree import find_peaks  # noqa: E402
from stage4_segment import drop_small  # noqa: E402

TOUCHING = np.ones((3, 3, 3), bool)     # voxels that share a corner belong together
TAIL_PEAKS = 200                        # the highest noise peaks; from them the number of still higher ones is estimated


class Noise(NamedTuple):
    heights: np.ndarray                 # of all peaks in the noise images, sorted
    voxels: int                         # size of the noise images together


def find_objects(raw, cell, noise, voxel_um):
    """Labels 1..n for one raw frame. cell: the cell mask in this frame."""
    image = clean_image(raw, voxel_um[2])
    peaks = find_peaks(image, cell)
    height = peaks.top - np.where(np.isfinite(peaks.saddle), peaks.saddle, 0)
    kept = peaks.place[(height >= lowest_height(height, noise, cell.sum())) & (height > 0)]
    return drop_small(grow_objects(image, cell, kept), max(2, round(SMALLEST_UM3 / voxel_um.prod())))


def clean_image(raw, pixel_um):
    smooth = ndimage.gaussian_filter(even_noise(raw), (0, BLUR_PX, BLUR_PX))
    return smooth - ndimage.grey_opening(smooth, footprint=disc(HAZE_UM / pixel_um))


def even_noise(raw):
    """Noise grows with brightness. After this (Anscombe) its SD is about 1 everywhere."""
    light = CAMERA_GAIN * (np.asarray(raw, np.float32) - CAMERA_ZERO) + 0.375 * CAMERA_GAIN ** 2
    return 2 / CAMERA_GAIN * np.sqrt(np.maximum(light, 0))


def disc(radius_px):
    """Flat, because the slices are too far apart for a ball."""
    r = max(radius_px, 1.0)
    n = int(r + 1e-6)
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    return (y ** 2 + x ** 2 <= r ** 2 + 1e-6)[None]


def lowest_height(heights, noise, voxels):
    """
    The height from which on at most FALSE_SHARE of the kept peaks are noise (Benjamini-Yekutieli, as in Thomas et al. 2023).
    Infinite if no peak stands out enough.
    """
    heights = np.sort(heights)[::-1]
    if not len(heights):
        return np.inf
    tail = noise.heights[-TAIL_PEAKS:]
    counted = len(noise.heights) - np.searchsorted(noise.heights, heights, side="left")
    estimated = TAIL_PEAKS * np.exp(-(heights - tail[0]) / max((tail - tail[0]).mean(), 1e-9))
    expected_noise = np.where(heights > tail[0], estimated, counted) / noise.voxels * voxels
    correction = np.log(len(heights)) + 0.5772 + 1 / (2 * len(heights))     # because the peaks are not independent
    good = np.flatnonzero(expected_noise * correction <= FALSE_SHARE * np.arange(1, len(heights) + 1))
    return heights[good[-1]] if len(good) else np.inf


def grow_objects(image, cell, peaks):
    objects = np.zeros(image.shape, np.int32)
    if not len(peaks):
        return objects
    seeds = np.zeros(image.shape, np.int32)
    seeds[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    areas = watershed(-image, seeds, connectivity=TOUCHING, mask=cell)
    for number, (box, peak) in enumerate(zip(ndimage.find_objects(areas), peaks), start=1):
        at = tuple(p - side.start for p, side in zip(peak, box))
        if image[box][at] > 0:
            pieces, _ = ndimage.label((areas[box] == number) & (image[box] >= CUT * image[box][at]), TOUCHING)
            objects[box][pieces == pieces[at]] = number
    return objects


def measure_noise(frames, cells, voxel_um):
    """
    How high peaks get by noise alone, from the dark surroundings of the cell in a few successive frames (t, z, y, x).

    Each noise image takes every slice from a random frame. That breaks up real structures, which continue through several
    slices, but keeps the noise that each camera pixel has of its own.
    """
    if len(frames) < 3:
        raise ValueError(f"at least 3 frames are needed to measure the noise, not {len(frames)}")
    total = frames.sum(0)
    even = np.stack([f - ndimage.gaussian_filter(f - total / len(frames), (0, SLOW_CHANGE_PX, SLOW_CHANGE_PX)) for f in frames])
    outside = np.logical_and.reduce([ndimage.distance_transform_edt(~c, sampling=voxel_um) > OUTSIDE_UM for c in cells])
    if not outside.any():
        raise ValueError("no voxel lies outside the cell in every frame")
    level = ndimage.gaussian_filter(total / len(frames), (0, 1, 1))
    dark = outside & (level <= np.median(level[outside]))       # the darker half, so that other cells do not count

    random = np.random.default_rng(1)
    slices = np.arange(frames.shape[1])
    heights = []
    for _ in range(NOISE_IMAGES):
        peaks = find_peaks(clean_image(even[random.integers(0, len(frames), len(slices)), slices], voxel_um[2]), outside)
        use = np.isfinite(peaks.saddle) & dark[tuple(peaks.place.T)]
        heights.append((peaks.top - peaks.saddle)[use])
    heights = np.sort(np.concatenate(heights))
    if len(heights) <= TAIL_PEAKS:
        raise ValueError(f"only {len(heights)} noise peaks: too little space around the cell")
    return Noise(heights, int(dark.sum()) * NOISE_IMAGES)
