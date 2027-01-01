#!/usr/bin/env python3
"""
Pictures for comparing S2 with the pipeline's earlier method (S0) by eye. Each object is outlined in its own colour.

  python tda/pictures.py --label no1 --list recordings.tsv --compare STAGE4_WORK_DIR --out DIR [--blind]

One frame, up to four places: where S0 finds most, where S2 finds most, and where one of them finds most that the other does not. Each
place shows three slices from above: without outlines, then with those of each method. The grey scale is the same in a row.

--blind calls the methods A and B and mixes the places, for a fair judgement. Which is which is written to no40_key.json: open it only
afterwards.
"""

# ------------------------------------------------------------------ settings you can tune
WINDOW_PX = 110             # size of a place
ZOOM = 4
BLACK, WHITE = 5, 99        # percent of the pixels shown as black, and from which percent on as white. Closer together = more contrast
GAMMA = 0.7                 # below 1 = dim parts brighter
CROSS_COLOUR = (80, 80, 255)    # blue, green, red
# ---------------------------------------------------------------------------------------

import argparse
import json
import zlib
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

import s2
from count_objects import numbered, pipeline_labels
from matching import centres, pair_up
from recording import FrameReader, Recording


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True)
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument("--compare", type=Path, required=True, metavar="STAGE4_WORK_DIR")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blind", action="store_true")
    args = parser.parse_args()
    _, movie, folder = next(line.split("\t")[:3] for line in args.list.read_text().splitlines() if line.startswith(f"{args.label}\t"))
    recording = Recording(movie, folder)
    t, raw, labels = objects_of_both(recording, pipeline_labels(recording, args.compare))
    places = choose_places(labels, recording.voxel_um)
    names = {"S0": f"S0: {labels['S0'].max()} objects", "S2": f"S2: {labels['S2'].max()} objects"}
    if args.blind:
        random = np.random.default_rng(zlib.crc32(args.label.encode()))         # the same for a recording every time
        order = [str(m) for m in random.permutation(list(labels))]
        names = dict(zip(order, "AB"))
        places = [places[i] for i in random.permutation(len(places))]
        labels = {m: labels[m] for m in order}
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [draw_place(raw, labels, names, f"place {i}" if args.blind else title, points) for i, (title, points) in enumerate(places, start=1)]
    sheet = np.vstack(rows)
    head = np.full((34, sheet.shape[1], 3), 255, np.uint8)
    write(head, f"{args.label}, frame {t}. One side of a picture: {WINDOW_PX * recording.voxel_um[2]:.0f} um", (6, 22))
    cv2.imwrite(str(args.out / f"{args.label}.png"), np.vstack([head, sheet]))
    if args.blind:
        key = {"methods": {letter: method for method, letter in names.items()}, "places": [title for title, _ in places]}
        (args.out / f"{args.label}_key.json").write_text(json.dumps(key, indent=1))
    print(f"{args.label}: frame {t}, {len(places)} places")


def objects_of_both(recording, pipeline):
    """The calmest frame and the objects of both methods in it, all cut to the cell."""
    t = recording.calm_frame()
    around = recording.around(t)
    part = recording.load(around, recording.hot_pixels(around))
    noise = s2.measure_noise(part.raw, part.cells, recording.voxel_um)
    raw, cell = part.raw[t - around[0]], part.cells[t - around[0]]
    whole = recording.onto_raw(numbered(FrameReader(pipeline).read(t)), t, recording.movie.read(t).shape)
    corner = part.corner.astype(int)
    s0 = whole[tuple(slice(c, c + n) for c, n in zip(corner, raw.shape))]
    return t, raw, {"S0": numbered(s0), "S2": s2.find_objects(raw, cell, noise, recording.voxel_um)}


def choose_places(labels, voxel_um):
    """[(title, the objects of interest)]"""
    points = {method: centres(image) for method, image in labels.items()}
    pairs = dict(zip(("S0", "S2"), pair_up(points["S0"] * voxel_um, points["S2"] * voxel_um)))
    places = [(f"busiest for {method}", points[method]) for method in points]
    places += [(f"most objects only {method} has", np.delete(points[method], pairs[method], axis=0)) for method in points]
    return [(title, found) for title, found in places if len(found)]


def window(points, shape):
    """The window with most of these points: its corner, and which points lie in it."""
    density = np.zeros(shape)
    np.add.at(density, tuple(np.clip(np.round(points[:, 1:]).astype(int), 0, np.array(shape) - 1).T), 1)
    middle = np.unravel_index(ndimage.gaussian_filter(density, WINDOW_PX / 5, mode="constant").argmax(), shape)
    y, x = (int(np.clip(m - WINDOW_PX // 2, 0, max(n - WINDOW_PX, 0))) for m, n in zip(middle, shape))
    return y, x, np.all((points[:, 1:] >= (y, x)) & (points[:, 1:] < (y + WINDOW_PX, x + WINDOW_PX)), axis=1)


def draw_place(raw, labels, names, title, points, crosses={}):
    """The window with most of these points: one picture without outlines and one for each method. crosses: places to mark, for some methods."""
    y, x, inside = window(points, raw.shape[1:])
    z = int(np.bincount(np.round(points[inside, 0]).astype(int)).argmax())
    # Three slices, so that an object that ends one slice away does not look as if it was missed
    box = (slice(max(z - 1, 0), z + 2), slice(y, y + WINDOW_PX), slice(x, x + WINDOW_PX))
    image = raw[box].max(axis=0)
    dark, bright = np.percentile(image, (BLACK, WHITE))
    grey = (np.clip((image - dark) / max(bright - dark, 1), 0, 1) ** GAMMA * 255).astype(np.uint8)
    pictures = [picture(grey, None, f"{title}: slices {box[0].start}-{min(z + 1, len(raw) - 1)}")]
    for method in labels:
        marks = [(b - x, a - y) for depth, a, b in crosses.get(method, ()) if box[0].start - 0.5 <= depth < box[0].stop - 0.5]
        pictures.append(picture(grey, labels[method][box].max(axis=0), names[method], marks))
    return np.hstack(pictures)


def picture(grey, labels, title, crosses=()):
    large = cv2.cvtColor(cv2.resize(grey, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    if labels is not None:
        enlarged = np.kron(labels.astype(np.int32), np.ones((ZOOM, ZOOM), np.int32))
        for n in np.unique(enlarged[enlarged > 0]):
            colour = cv2.cvtColor(np.uint8([[[int(n) * 67 % 180, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
            outline, _ = cv2.findContours((enlarged == n).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(large, outline, -1, colour, 1)
    for x, y in crosses:
        cv2.drawMarker(large, (int(ZOOM * (x + 0.5)), int(ZOOM * (y + 0.5))), CROSS_COLOUR, cv2.MARKER_TILTED_CROSS, 14, 2)
    framed = np.full((large.shape[0] + 28, large.shape[1] + 6, 3), 255, np.uint8)
    framed[28:, 3:-3] = large
    write(framed, title, (6, 19))
    return framed


def write(image, text, place):
    cv2.putText(image, text, place, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)


if __name__ == "__main__":
    main()
