"""
Outlines for the mitochondria that S2 has found. S2's own outline is only the bright core; each method here grows it to the whole shape.

  lower_cut    down to a smaller share of the peak's brightness
  halfway      down to halfway between the peak and its surroundings. Uses an image from which only wider haze is removed, because
               S2's haze filter also takes light from the middle of wide mitochondria
  classifier   as far as ilastik sees mitochondria
  edge         to where the brightness changes fastest
  majority     what at least two of the other four agree on (VOTERS)

For all of them: the core always belongs to the object, the object is one piece inside the cell, and neighbours share no voxel.
Objects keep their number. Small ones that come and go are removed as noise (SMALL_UM3).
"""

# ------------------------------------------------------------------ settings you can tune
LOWER_CUT = 0.6             # share of the peak's brightness (in S2's image) where an object ends. Smaller = larger objects
HALFWAY_HAZE_UM = 2.0       # light wider than this radius is haze. At 1.5 a mitochondrion of 4 um width stays almost empty
MEASURED_SURROUNDINGS = True    # measure the surroundings of each object. False = take what the haze filter leaves as 0; noise makes that too low
HALFWAY_SHARE = 0.5         # 0.5 = halfway between the surroundings and the peak. Smaller = larger objects
CLASSIFIER_LIMIT = 0.5      # ilastik's probability from which on a voxel can belong to an object. Smaller = larger objects
EDGE_BLUR_PX = 0.7          # against noise. Larger = smoother edges, but small objects become too large
EDGE_BACKGROUND = 0.15      # below this share of the peak's height a voxel is surely background ...
EDGE_INSIDE = 0.8           # ... and above this share it surely belongs to the object
VOTERS = ("halfway", "classifier", "edge", "lower_cut")     # the methods that vote in majority
VOTES_NEEDED = 2            # so many of them have to agree on a voxel. Larger = smaller objects
SMALL_UM3 = 0.5             # objects with a smaller outline stay only if the frames before and after both have them. 0 = keep all
# ---------------------------------------------------------------------------------------

from typing import NamedTuple

import cv2
import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed

import s2

METHODS = ("lower_cut", "halfway", "classifier", "edge", "majority")
SMOOTH_PX = 1.0
RING_UM = (0.9, 1.6)         # where the surroundings of an object are measured: this far from its core
FEW_VOXELS = 20


class Scene(NamedTuple):
    raw: np.ndarray             # one frame (z, y, x), in counts
    cell: np.ndarray            # the cell mask in this frame
    cores: np.ndarray           # S2's objects, 1..n
    voxel_um: np.ndarray
    probability: np.ndarray     # ilastik's, in the place of the raw frame; only for classifier and majority
    seen: np.ndarray = None     # for each object: share of the neighbouring frames that have it too. None = not known


def draw(scene, method):
    """New labels with the numbers of the cores."""
    if not scene.cores.any():
        return scene.cores.copy()
    labels = one_piece(globals()[method](scene), scene.cores)
    return np.where(np.append(False, doubtful(labels, scene))[labels], 0, labels)


def doubtful(labels, scene):
    """For each object: is it to be removed as noise?"""
    size = np.bincount(labels.ravel(), minlength=scene.cores.max() + 1)[1:] * scene.voxel_um.prod()
    return (size < SMALL_UM3) & ((1 if scene.seen is None else scene.seen) < 1)


def lower_cut(scene):
    return down_to(s2.clean_image(scene.raw, scene.voxel_um[2]), scene, LOWER_CUT)


def halfway(scene):
    image = without_haze(scene)
    return down_to(image, scene, HALFWAY_SHARE, surroundings(image, scene))


def classifier(scene):
    return share_out(smooth(scene.raw, SMOOTH_PX), scene.cores, scene.cell & (scene.probability > CLASSIFIER_LIMIT))


def edge(scene):
    image = without_haze(scene)
    areas = share_out(image, scene.cores, scene.cell)
    floor, top = surroundings(image, scene), peaks(image, scene.cores)
    height = (image - floor[areas]) / np.maximum(top - floor, 1e-6)[areas]          # 0 = like the surroundings, 1 = like the peak
    background = scene.cores.max() + 1
    markers = np.where(areas == 0, 0, np.where(height >= EDGE_INSIDE, areas, np.where(height <= EDGE_BACKGROUND, background, 0)))
    markers = np.where(scene.cores > 0, scene.cores, markers)
    slope = np.sqrt(sum(change ** 2 for change in np.gradient(smooth(scene.raw, EDGE_BLUR_PX), *scene.voxel_um)))
    labels = watershed(slope, markers, connectivity=s2.TOUCHING, mask=scene.cell)
    return np.where(labels == background, 0, labels)


def majority(scene):
    drawn = np.stack([one_piece(globals()[name](scene), scene.cores) for name in VOTERS])
    votes = np.stack([sum((mine == other).astype(np.uint8) for other in drawn) for mine in drawn]) * (drawn > 0)
    winner = np.take_along_axis(drawn, votes.argmax(0)[None], 0)[0]
    return np.where(votes.max(0) >= VOTES_NEEDED, winner, 0)


# ---------------------------------------------------------------- shared steps

def smooth(raw, pixels):
    return ndimage.gaussian_filter(np.asarray(raw, np.float32), (0, pixels, pixels))


def without_haze(scene):
    """In counts above the surroundings."""
    image = smooth(scene.raw, SMOOTH_PX)
    disc = s2.disc(HALFWAY_HAZE_UM / scene.voxel_um[2])[0].astype(np.uint8)
    return image - np.stack([cv2.morphologyEx(layer, cv2.MORPH_OPEN, disc) for layer in image])


def down_to(image, scene, share, floor=0):
    areas = share_out(image, scene.cores, scene.cell)
    level = floor + share * (peaks(image, scene.cores) - floor)
    return np.where(image >= level[areas], areas, 0)


def surroundings(image, scene):
    """Median brightness in the slices of each core, RING_UM away from all cores. 0 where neighbours leave no space."""
    floor = np.zeros(scene.cores.max() + 1)
    if not MEASURED_SURROUNDINGS:
        return floor
    apart = np.stack([ndimage.distance_transform_edt(layer == 0) if layer.any() else np.full(layer.shape, np.inf) for layer in scene.cores]) * scene.voxel_um[2]
    ring = (apart >= RING_UM[0]) & (apart <= RING_UM[1])
    reach = int(np.ceil(RING_UM[1] / scene.voxel_um[2]))
    for number, (depth, *sides) in enumerate(ndimage.find_objects(scene.cores), start=1):
        box = (depth, *(slice(max(side.start - reach, 0), side.stop + reach) for side in sides))
        if ring[box].sum() >= FEW_VOXELS:
            floor[number] = max(np.median(image[box][ring[box]]), 0)
    return floor


def share_out(image, cores, region):
    """Divides the region between the cores: each grows downhill until it meets a neighbour."""
    return watershed(-image, cores, connectivity=s2.TOUCHING, mask=region | (cores > 0))


def peaks(image, cores):
    """Brightest value of each core, by its number."""
    return np.append(0, ndimage.maximum(image, cores, range(1, cores.max() + 1)))


def one_piece(labels, cores):
    """Puts the cores back, and drops everything that is not connected to them."""
    labels = np.where(cores > 0, cores, labels)
    result = np.zeros_like(cores)
    for number, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is not None:
            pieces, _ = ndimage.label(labels[box] == number, s2.TOUCHING)
            keep = np.unique(pieces[cores[box] == number])
            result[box][np.isin(pieces, keep[keep > 0])] = number
    return result
