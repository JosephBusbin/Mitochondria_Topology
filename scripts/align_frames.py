#!/usr/bin/env python3
"""
Measure how the sample drifts during a recording, and undo it (Stage 3).

As in Fast4DReg (Pylvanainen et al. 2023), each stack is reduced to flat pictures: from above for the sideways drift,
then from the side for the drift in depth. Every frame is compared with the first one by phase correlation.
"""

# ------------------------------------------------------------------ settings you can tune
MAX_STEP_XY_PX = 25     # largest believable drift from one frame to the next, sideways ...
MAX_STEP_Z = 5          # ... and in slices. The total drift may be larger
SMOOTHING_PX = 2.0      # blur before comparing
BACKGROUND_PX = 25.0    # wider blur that is subtracted, because the camera's fixed pattern would look like "no drift"
JUMP_XY_UM = 1.0        # a frame this far out of line with its four neighbours is an alignment jump: the alignment has failed there
JUMP_Z_UM = 1.5
# ---------------------------------------------------------------------------------------

import cv2
import numpy as np
from scipy import ndimage


def find_drift(stack):
    """The shift (z, y, x) in pixels that puts each frame of a (T, Z, Y, X) stack back onto frame 0."""
    drift = np.zeros((len(stack), 3), np.float32)
    from_above = [without_background(frame.max(axis=0), (1, 1)) for frame in stack]
    drift[:, 1:] = follow(from_above, MAX_STEP_XY_PX)

    # Seen along y, with the drift in x already undone. Not blurred along z: there are too few slices.
    from_side = []
    for frame, (_, _, dx) in zip(stack, drift):
        picture = frame.max(axis=1).astype(np.float32)
        if len(from_side):
            picture = ndimage.shift(picture, (0, float(dx)), order=1, mode="nearest")
        from_side.append(without_background(picture, (0, 1)))
    drift[:, 0] = follow(from_side, MAX_STEP_Z)[:, 0]
    return drift


def undo_drift(stack, drift):
    """Shift every frame, in place to save memory."""
    for t in range(1, len(stack)):
        if (np.abs(drift[t]) > 1e-3).any():
            stack[t] = ndimage.shift(stack[t], drift[t], order=1, mode="nearest")


def share_in_view(mask, drift):
    """For each frame, the share of the cell mask that was inside the image. The rest shows only a copy of the image's edge."""
    shares = []
    for shift in np.round(drift).astype(int):
        # Undoing a shift of +5 leaves the first 5 rows without data, a shift of -5 the last 5
        filled = tuple(slice(max(s, 0), max(n + min(s, 0), 0)) for s, n in zip(shift, mask.shape))
        shares.append(float(mask[filled].sum() / max(mask.sum(), 1)))
    return shares


def jump_frames(drift_um):
    """True for each frame that is out of line with the two frames before and after it. drift_um: (frame, zyx)"""
    jumps = []
    for t in range(len(drift_um)):
        neighbours = [drift_um[n] for n in (t - 2, t - 1, t + 1, t + 2) if 0 <= n < len(drift_um)]
        z, y, x = drift_um[t] - np.median(neighbours, axis=0)
        jumps.append(np.hypot(x, y) > JUMP_XY_UM or abs(z) > JUMP_Z_UM)
    return np.array(jumps)


def without_background(picture, axes):
    """Blur a little and subtract a wide blur, along the axes marked with 1."""
    picture = picture.astype(np.float32)
    fine, wide = (ndimage.gaussian_filter(picture, [size * a for a in axes]) for size in (SMOOTHING_PX, BACKGROUND_PX))
    return np.maximum(fine - wide, 0)


def follow(pictures, max_step):
    """Shift (down, across) of each picture back onto the first one."""
    height, width = pictures[0].shape
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    shifts = np.zeros((len(pictures), 2), np.float32)
    for t in range(1, len(pictures)):
        last = shifts[t - 1]
        direct = -moved(pictures[0], pictures[t], window)
        if np.abs(direct - last).max() <= max_step:
            shifts[t] = direct
        else:
            # An impossible jump: trust the comparison with the frame before instead
            from_last = last - moved(pictures[t - 1], pictures[t], window)
            shifts[t] = last + np.clip(from_last - last, -max_step, max_step)
    return shifts


def moved(first, second, window):
    """How far (down, across) the content moved from the first picture to the second."""
    (across, down), _ = cv2.phaseCorrelate(first, second, window=window)
    return np.array([down, across], np.float32)
