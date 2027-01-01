"""Are the objects of one frame there again in the next? Places are (n, 3) arrays in um (z, y, x), with the drift removed."""

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

SAME_XY_UM, SAME_Z_UM = 0.6, 1.5        # objects that are closer than this are the same object. Slices are far apart, so z may differ more
CHANCE_UM = 3.0                         # objects moved by this much are found again only by chance


def pair_up(a, b):
    """One-to-one pairs of objects in a and b that lie close enough: (numbers in a, numbers in b). The nearest go together."""
    if not len(a) or not len(b):
        return np.zeros(0, int), np.zeros(0, int)
    apart = a[:, None] - b[None]
    across = np.hypot(apart[..., 1], apart[..., 2])
    close = (across <= SAME_XY_UM) & (np.abs(apart[..., 0]) <= SAME_Z_UM)
    i, j = linear_sum_assignment(np.where(close, across, 1e6))
    return i[close[i, j]], j[close[i, j]]


def share_seen(here, others):
    """For each object here, the share of the other frames that have it too. None if there are no other frames."""
    if not others:
        return None
    seen = np.zeros(len(here))
    for other in others:
        seen[pair_up(here, other)[0]] += 1 / len(others)
    return seen


def found_again(now, later):
    """(share of the objects that are found again, the share to expect by chance)"""
    if not len(now):
        return float("nan"), float("nan")
    shifted = [now + CHANCE_UM * np.array(d) for d in ((0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    return len(pair_up(now, later)[0]) / len(now), float(np.mean([len(pair_up(s, later)[0]) for s in shifted])) / len(now)


def centres(labels):
    """The middle of each object, in voxels."""
    return np.array(ndimage.center_of_mass(labels > 0, labels, range(1, labels.max() + 1))).reshape(-1, 3)
