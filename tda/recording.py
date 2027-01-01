"""
A recording together with what the pipeline measured on it (Stage 3: cell mask, drift, pixel size).

  recording = Recording(movie, folder)      folder: the pipeline's output for this recording
  part = recording.load(frames)             these raw frames, cut to the cell, without hot pixels, and the cell mask in each of them
"""

import csv
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import tifffile
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from align_frames import jump_frames  # noqa: E402
from tiff_io import read_tiff  # noqa: E402

NOISE_FRAMES = 8            # the noise is measured in this many successive frames
MARGIN_PX = (2, 40, 40)     # space kept around the cell (z, y, x), for measuring the noise
HOT_SD = 8.0                # a pixel that is this many SD brighter than its surroundings at all depths is a fault of the camera


class Part(NamedTuple):
    raw: np.ndarray         # (frame, z, y, x)
    cells: np.ndarray       # the cell mask, moved to where the cell is in each raw frame
    corner: np.ndarray      # voxel (z, y, x) of the whole image where this part begins


def read_drift(file):
    """(frame, zyx), in pixels."""
    with open(file, newline="") as f:
        return np.array([[float(row[k]) for k in ("dz_px", "dy_px", "dx_px")] for row in csv.DictReader(f)])


class Recording:
    def __init__(self, movie, folder):
        self.name = Path(movie).name.removesuffix(".ome.tif")
        self.folder = Path(folder)
        record = json.loads((self.folder / f"{self.name}_provenance.json").read_text())
        size = record["calibration"]
        self.voxel_um = np.array([size["dz_um"], size["dy_um"], size["dx_um"]])
        self.interval_s = float(size["dt_s"])
        self.crop = np.array(record["stage3_preprocessing_metrics"]["crop_origin_xyz_px"][::-1])
        self.drift = read_drift(self.folder / f"{self.name}_drift_shifts.csv")
        self.mask = read_tiff(self.folder / f"{self.name}_cell_mask.tif", axes="ZYX")[0] > 0
        self.cell_um3 = float(self.mask.sum() * self.voxel_um.prod())
        self.jumps = jump_frames(self.drift * self.voxel_um)            # frames where the alignment failed
        self.movie = FrameReader(movie, record["channel_mapping"]["channel_mito"] - 1)
        self.n_frames = self.movie.n_frames
        if len(self.drift) != self.n_frames:
            raise ValueError(f"{self.name}: drift of {len(self.drift)} frames, but {self.n_frames} frames")

    def around(self, t, n=NOISE_FRAMES):
        """n successive frames with t in the middle, or as near to it as possible."""
        first = int(np.clip(t - n // 2, 0, max(self.n_frames - n, 0)))
        return range(first, min(first + n, self.n_frames))

    def calm_frame(self):
        """The frame in the middle half of the recording after which the cell moves least."""
        step = np.linalg.norm(np.diff(self.drift, axis=0) * self.voxel_um, axis=1)
        first, last = len(step) // 4, max(len(step) * 3 // 4, len(step) // 4 + 1)
        return first + int(step[first:last].argmin())

    def load(self, frames, hot_pixels):
        raw = [self.movie.read(t) for t in frames]
        corners = np.array([np.round(self.crop - self.drift[t]) for t in frames])
        low = np.maximum(corners.min(0) - MARGIN_PX, 0).astype(int)
        high = np.minimum(corners.max(0) + self.mask.shape + np.array(MARGIN_PX), raw[0].shape).astype(int)
        box = tuple(slice(a, b) for a, b in zip(low, high))
        return Part(np.stack([repair(image, hot_pixels)[box] for image in raw]).astype(np.float32),
                    np.stack([self.onto_raw(self.mask, t, raw[0].shape)[box] for t in frames]), low.astype(float))

    def hot_pixels(self, frames):
        images = np.stack([self.movie.read(t) for t in frames])
        dark_slices = np.sort(images.mean((0, 2, 3)).argsort()[:max(images.shape[1] // 2, 4)])
        return find_hot_pixels(images[:, dark_slices].mean(0))

    def onto_raw(self, volume, t, shape):
        """Put a volume of the aligned and cut images (mask or labels) back to its place in raw frame t."""
        start = np.round(self.crop - self.drift[t]).astype(int)
        target = tuple(slice(max(a, 0), max(min(a + n, s), 0)) for a, n, s in zip(start, volume.shape, shape))
        image = np.zeros(shape, volume.dtype)
        image[target] = volume[tuple(slice(side.start - a, side.stop - a) for side, a in zip(target, start))]
        return image

    def from_raw(self, part, corner, t):
        """The way back: a part of raw frame t, which begins at this corner, in the place of the aligned and cut images."""
        start = np.round(self.crop - self.drift[t]).astype(int) - np.asarray(corner, int)
        inside = tuple(slice(max(a, 0), max(min(a + n, s), 0)) for a, n, s in zip(start, self.mask.shape, part.shape))
        image = np.zeros(self.mask.shape, part.dtype)
        image[tuple(slice(side.start - a, side.stop - a) for side, a in zip(inside, start))] = part[inside]
        return image


class FrameReader:
    """Reads single frames (z, y, x), because whole recordings reach 11 GB."""

    def __init__(self, path, channel=0):
        self.pages = tifffile.TiffFile(path).series[0]
        axes, shape = self.pages.axes, self.pages.shape
        step = {axis: int(np.prod([n for a, n in zip(axes[i + 1:], shape[i + 1:]) if a not in "YX"])) for i, axis in enumerate(axes)}
        size = dict(zip(axes, shape))
        self.n_frames = size.get("T", 1)
        self.first, self.per_frame = channel * step.get("C", 0), step.get("T", 0)
        self.slices = [z * step["Z"] for z in range(size["Z"])]

    def read(self, t):
        return np.stack([self.pages.pages[self.first + t * self.per_frame + z].asarray() for z in self.slices])


def find_hot_pixels(slices):
    """
    [(y, x)] of pixels that are bright in both the upper and the lower half of the dark slices. Tissue differs between the two, a
    fault of the camera does not. Groups of more than two pixels are left alone: they are pieces of a cell.
    """
    hot = np.ones(slices.shape[1:], bool)
    for half in (slices[:len(slices) // 2], slices[len(slices) // 2:]):
        image = half.mean(0)
        excess = image - ndimage.median_filter(image, 9)
        hot &= excess > HOT_SD * 1.4826 * np.median(np.abs(excess - np.median(excess)))
    groups, _ = ndimage.label(hot, np.ones((3, 3)))
    hot &= np.bincount(groups.ravel())[groups] <= 2
    return [(int(y), int(x)) for y, x in np.argwhere(hot)]


def repair(image, hot_pixels):
    """Replace each hot pixel by the median of its good neighbours. Otherwise it looks like a thin rod that never moves."""
    repaired, hot = image.copy(), set(hot_pixels)
    for y, x in hot:
        near = [(b, a) for b in range(max(y - 1, 0), min(y + 2, image.shape[1])) for a in range(max(x - 1, 0), min(x + 2, image.shape[2])) if (b, a) not in hot]
        repaired[:, y, x] = np.median([image[:, b, a] for b, a in near], axis=0)
    return repaired
