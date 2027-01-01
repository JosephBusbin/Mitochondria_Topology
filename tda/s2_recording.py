"""
S2 for a whole recording, in the place of Stage 4's default method: the mitochondria that S2 finds in the raw frames (s2.py), with
whole outlines (outlines.py), as numbered labels on Stage 3's aligned and cut images.

The shift between a raw frame and its aligned image is no whole number of voxels, so labels moved by whole voxels are off by up to
half a voxel, in depth up to half a slice. find_objects returns this rest for each frame, and Stage 5A adds it to the places.
"""

# ------------------------------------------------------------------ settings you can tune
OUTLINE = "majority"        # one of the methods in outlines.py
# ---------------------------------------------------------------------------------------

import numpy as np

import outlines
import s2
from matching import centres, share_seen
from recording import NOISE_FRAMES, Recording


def find_objects(movie, folder, probability):
    """
    (labels, rest). labels: (frame, z, y, x) like probability, numbered 1..n in each frame. rest: (frame, zyx) in voxels.
    folder: where Stage 3's results are. probability: ilastik's, which has a vote in the outlines.
    """
    recording = Recording(movie, folder)
    hot, noise = hot_pixels_and_noise(recording)
    blocks = [range(first, min(first + NOISE_FRAMES, recording.n_frames)) for first in range(0, recording.n_frames, NOISE_FRAMES)]

    cores, places = [], []
    for block in blocks:
        for t, raw, cell, corner in frames_of(recording, block, hot):
            found = s2.find_objects(raw, cell, noise, recording.voxel_um).astype(np.uint16)
            cores.append(found)
            places.append((centres(found) + corner + recording.drift[t]) * recording.voxel_um)
    seen = seen_beside(places, recording.jumps)

    labels, whole = np.zeros(probability.shape, np.uint16), recording.movie.read(0).shape
    for block in blocks:
        for t, raw, cell, corner in frames_of(recording, block, hot):
            box = tuple(slice(int(c), int(c) + n) for c, n in zip(corner, raw.shape))
            scene = outlines.Scene(raw, cell, cores[t].astype(np.int32), recording.voxel_um, recording.onto_raw(probability[t], t, whole)[box], seen[t])
            labels[t] = s2.drop_small(recording.from_raw(outlines.draw(scene, OUTLINE), corner, t), 1)
            print(f"  frame {t + 1}/{recording.n_frames}: {labels[t].max()} objects", flush=True)
    exact = recording.crop - recording.drift
    return labels, np.round(exact) - exact


def hot_pixels_and_noise(recording):
    """Measured once, around the calmest frame, so that the objects of a frame do not depend on it."""
    calm = recording.around(recording.calm_frame())
    hot = recording.hot_pixels(calm)
    part = recording.load(calm, hot)
    return hot, s2.measure_noise(part.raw, part.cells, recording.voxel_um)


def frames_of(recording, block, hot):
    """(frame, raw image, cell mask, corner) for each frame of a block. The images are cut around the cell."""
    around = recording.around(block[0] + NOISE_FRAMES // 2)
    part = recording.load(around, hot)
    for t in block:
        yield t, part.raw[t - around[0]], part.cells[t - around[0]], part.corner


def seen_beside(places, jumps):
    """For each frame: matching.share_seen in the frames before and after. Where the alignment jumps, frames cannot be compared."""
    usable = lambda t, n: 0 <= n < len(places) and not jumps[t] and not jumps[n]
    return [share_seen(here, [places[n] for n in (t - 1, t + 1) if usable(t, n)]) for t, here in enumerate(places)]
