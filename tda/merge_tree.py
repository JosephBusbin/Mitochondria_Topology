"""
Persistent homology of the bright spots in a 3D image: which peaks are there, and how far does each one stand out?

Think of the image as a landscape with brightness as height, under water that sinks slowly. Each peak appears as an island. When two
islands grow together, the lower one ends there: at its saddle. The height of a peak above its saddle is its persistence. Noise gives
many peaks with little persistence.
"""

from typing import NamedTuple

import numpy as np
from numba import njit

NEIGHBOURS = np.array([(z, y, x) for z in (-1, 0, 1) for y in (-1, 0, 1) for x in (-1, 0, 1) if (z, y, x) != (0, 0, 0)])


class Peaks(NamedTuple):
    """All peaks, the brightest first."""
    place: np.ndarray           # (n, 3) voxels
    top: np.ndarray             # brightness of the peak
    saddle: np.ndarray          # brightness of its saddle; -inf for a peak that never joins a brighter one


def find_peaks(image, region):
    """Only voxels inside the region count. Of equally bright voxels the first one goes first."""
    values = image.astype(np.float64).ravel()
    inside = np.flatnonzero(region)
    peak, saddle = flood(inside[np.argsort(-values[inside], kind="stable")], image.shape, NEIGHBOURS)
    return Peaks(np.stack(np.unravel_index(peak, image.shape), axis=1), values[peak], np.where(saddle >= 0, values[saddle], -np.inf))


@njit(cache=False)
def flood(order, shape, neighbours):
    """order: the voxels from bright to dim. Returns the voxel of each peak and of its saddle (-1: none)."""
    nz, ny, nx = shape
    island = np.full(nz * ny * nx, -1, np.int32)        # which peak a voxel belongs to; -1 = still under water
    peak = [np.int64(0) for _ in range(0)]              # numba has to know the type of an empty list
    saddle = [np.int64(0) for _ in range(0)]
    joined = [np.int64(0) for _ in range(0)]            # the island that an island has become part of; itself if none
    for voxel in order:
        z, y, x = voxel // (ny * nx), (voxel // nx) % ny, voxel % nx
        mine = -1
        for dz, dy, dx in neighbours:
            if not (0 <= z + dz < nz and 0 <= y + dy < ny and 0 <= x + dx < nx):
                continue
            other = island[((z + dz) * ny + y + dy) * nx + x + dx]
            if other < 0:
                continue
            while joined[other] != other:
                joined[other] = joined[joined[other]]   # a shortcut for the next time
                other = joined[other]
            if mine < 0:
                mine = other
            elif other != mine:                         # two islands meet: the one with the lower peak ends
                mine, ends = min(mine, other), max(mine, other)
                joined[ends] = mine
                saddle[ends] = voxel
        if mine < 0:                                    # no neighbour above water: a new peak
            mine = len(peak)
            peak.append(voxel)
            saddle.append(-1)
            joined.append(mine)
        island[voxel] = mine
    return np.array(peak, dtype=np.int64), np.array(saddle, dtype=np.int64)
