#!/usr/bin/env python3
"""
Made-up recordings with known mitochondria, to test S2 and the pipeline's default method S0 or to try other settings.

  python tda/benchmark.py movies --background BACKGROUND.npz --seeds 1 2 3 --out DIR
  python tda/benchmark.py score  --movies DIR --pipeline STAGE4_WORK_DIR [--set CUT=0.5 ...]

Between the two, run Stages 3 and 4 on the movies with METHOD: S0 (tda/slurm/pipeline_in.sbatch), because both methods need the cell mask
and the drift.

movies   one cell with a cell body, a curved process and an endfoot, and mitochondria that rest, move, touch, split or merge.
         Brightness, haze and noise are as in our recordings: every seed is made in the four LOOKS
score    an object is right if a real mitochondrion lies within the limits of matching.py. Prints for each look:
           F1         of precision (share of objects that are right) and recall (share of mitochondria found)
           crowded    recall for mitochondria with a neighbour closer than 2 um
           touching   share of touching pairs that are found as two
         --set tries another value for a setting of s2.py
background   collects the camera's real background from a recording with much empty space. Already done:
         $TDA_ROOT/results/camera_background.npz. It is never committed, because it holds real image data

movies also writes *_truth_labels.tif: the visible shape of every mitochondrion in the place of the raw frame, out to half its own brightness.
With --varied the mitochondria differ in width, length and bend; otherwise all are thin, straight rods.

Seeds 101 and higher were kept for the final tests of Phases 3 to 6. Use lower ones for trying things out.
"""

# ------------------------------------------------------------------ settings you can tune
# Brightness of a typical mitochondrion above its surroundings and haze inside the cell, in counts, as in four real recordings
LOOKS = {"dim": (11, 8), "typical": (147, 54), "hazy": (94, 310), "bright_hazy": (823, 1670)}
CONTRAST_SPREAD = 0.9       # how much mitochondria of one cell differ (SD of the logarithm)
CROWD_PER_100_UM3 = 3.0     # resting mitochondria in the cell body and endfoot, so that they lie as close together as in real cells
CLOSEST_UM = 0.8            # smallest distance between those
VARIED_WIDTH_UM = (0.45, 1.5)       # with --varied: thinnest and widest resting mitochondrion,
VARIED_LENGTH_UM = (0.4, 4.0)       # shortest and longest,
VARIED_BEND = 2.0                   # and the strongest bend, in radians from one end to the other
MOVING_WIDTH_UM = (0.45, 0.9)       # those in the process have less space
SIZES = {
    "small": dict(frames=8, slices=14, height=160, width=200, motile=4, resting=4, pairs=1),
    "realistic": dict(frames=30, slices=49, height=664, width=952, motile=14, resting=16, pairs=3)}     # needs 28 GB of memory
PIXEL_UM, SLICE_UM, INTERVAL_S = 0.1877, 1.0, 11.7
FADING = 0.985              # brightness from one frame to the next
# ---------------------------------------------------------------------------------------

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import s2
from count_objects import check_method, numbered
from matching import centres, pair_up
from recording import FrameReader, Recording
from tiff_io import write_tiff

VOXEL_UM = np.array([SLICE_UM, PIXEL_UM, PIXEL_UM])
WIDTH_UM = 0.45                             # of a mitochondrion
BLUR = (0.6 / SLICE_UM, 1.2, 1.2)           # of the microscope, in voxels
DARKEST = 103.0                             # counts without any light from the cell
# How haze spreads in and around the cell: (share of the light, blur sideways in um, blur in depth in um), measured in 7 recordings
HAZE_SPREAD = ((0.0190, 0.225, 0.6), (0.0027, 1.5, 2.0), (0.0984, 8.0, 8.0), (0.1171, 15.0, 12.0), (0.7692, 30.0, 20.0))
TILE_PX, TILE_SLICES = 32, 40               # for collecting the background


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("movies")
    p.add_argument("--background", type=Path, required=True)
    p.add_argument("--size", choices=SIZES, default="small")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--varied", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("score")
    p.add_argument("--movies", type=Path, required=True)
    p.add_argument("--pipeline", type=Path, required=True)
    p.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE")
    p = commands.add_parser("background")
    p.add_argument("--movie", type=Path, required=True)
    p.add_argument("--first-frame", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "movies":
        background = dict(np.load(args.background))
        for seed in args.seeds:
            for look in LOOKS:
                make_movie(args.out, f"{look}_{'varied' if args.varied else args.size}_seed{seed}", args.size, look, seed, background, args.varied)
    elif args.command == "score":
        for name, value in (setting.split("=") for setting in args.set):
            setattr(s2, name, type(getattr(s2, name))(value))
        score_all(args.movies, args.pipeline)
    else:
        np.savez_compressed(args.out, **collect_background(args.movie, args.first_frame))


# ---------------------------------------------------------------- making a recording

class Cell:
    """A cell body, a process along a curved line, and an endfoot. Places are voxels (z, y, x)."""

    def __init__(self, shape, random):
        z, y, x = shape
        self.shape = shape
        self.body, self.body_um = np.array([z / 2, y * 0.78, x * 0.72]), np.array([4.0, 6.0, 7.5])         # middle and half axes
        self.endfoot, self.endfoot_um = np.array([z / 2 + random.uniform(-2, 2) / SLICE_UM, y * 0.16, x * 0.22]), np.array([2.5, 4.5, 4.5])
        bend = np.array([z / 2, y * 0.30 + random.uniform(-0.05, 0.05) * y, x * 0.75])
        s = np.linspace(0, 1, 400)[:, None]
        self.path = (1 - s) ** 2 * self.body + 2 * (1 - s) * s * bend + s ** 2 * self.endfoot
        self.along_um = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.path * VOXEL_UM, axis=0), axis=1))])
        self.mask = self.draw(process_radius_um=1.1)

    def draw(self, process_radius_um):
        place = np.indices(self.shape, np.float64)
        within = lambda middle, half: sum(((place[k] - middle[k]) * VOXEL_UM[k] / half[k]) ** 2 for k in range(3)) <= 1
        mask = within(self.body, self.body_um) | within(self.endfoot, self.endfoot_um)
        reach = np.ceil(process_radius_um / VOXEL_UM).astype(int) + 1
        for point in self.path[::2]:
            start = np.maximum(np.round(point).astype(int) - reach, 0)
            box = tuple(slice(a, b) for a, b in zip(start, np.minimum(np.round(point).astype(int) + reach + 1, self.shape)))
            mask[box] |= sum(((place[k][box] - point[k]) * VOXEL_UM[k]) ** 2 for k in range(3)) <= process_radius_um ** 2
        return mask

    def point(self, um):
        """The voxel this far along the process, from the middle of the cell body."""
        return np.array([np.interp(np.clip(um, 0, self.along_um[-1]), self.along_um, self.path[:, k]) for k in range(3)])

    def direction(self, um):
        step = (self.point(min(self.along_um[-1], um + 0.5)) - self.point(max(0.0, um - 0.5))) * VOXEL_UM
        return step / np.linalg.norm(step)

    def leaves_body(self):
        """How far along the process it leaves the cell body, with a margin of 0.5 um."""
        for um in np.linspace(0, self.along_um[-1], 400):
            if (((self.point(um) - self.body) * VOXEL_UM / self.body_um) ** 2).sum() > 1:
                return um + 0.5


def make_movie(folder, name, size, look, seed, background, varied=False):
    # Two sources of random numbers: the shapes stay the same for a seed, whatever the look. Changing the order in which numbers are
    # drawn changes the movies, and scores can no longer be compared with older ones.
    shapes, light = np.random.default_rng(seed), np.random.default_rng([seed, 1])
    plan = SIZES[size]
    shape = (plan["slices"], plan["height"], plan["width"])
    contrast, haze = LOOKS[look]
    cell = Cell(shape, shapes)
    objects, touching = place_objects(cell, plan, shapes)
    haze_field = make_haze(cell.mask, light)
    add_crowd(objects, cell, light)
    set_brightness(objects, light)
    if varied:
        objects = vary_shapes(objects, cell, np.random.default_rng([seed, 2]))
    drift = np.zeros((plan["frames"], 3))
    for t in range(1, len(drift)):
        drift[t] = drift[t - 1] + (0.0, *shapes.normal(0, 1.5, 2))
        drift[t, 0] += (t == len(drift) // 3) / SLICE_UM

    peak = np.zeros((9, 41, 41), np.float32)
    peak[tuple((rod(1.2, np.array([0.0, 1.0, 1.0])) + (4, 20, 20)).T)] = 1
    peak = ndimage.gaussian_filter(peak, BLUR).max()            # what blurring leaves of a mitochondrion of brightness 1
    solid = cell.mask.astype(np.float32)
    cell_image = 60 * ndimage.gaussian_filter(solid, (0.8 / SLICE_UM, 1.5, 1.5)) + 25 * ndimage.gaussian_filter(solid, (4 / SLICE_UM, 25, 25))
    movie, truth, outlines = np.zeros((len(drift), 2, *shape), np.uint16), [], np.zeros((len(drift), *shape), np.uint16)
    for t in range(len(drift)):
        mito, present = draw_objects(objects, cell, t)
        truth.append(present)
        outlines[t] = ndimage.shift(visible_shapes(objects, cell, t), drift[t], order=0)
        for channel, image in enumerate((ndimage.gaussian_filter(mito, BLUR) / peak * contrast + haze * haze_field, cell_image)):
            image = image * FADING ** t
            if t:
                image = ndimage.shift(image, drift[t], order=1, mode="nearest")
            movie[t, channel] = np.clip(np.rint(expose(image, background, light)), 0, 65535)
    folder.mkdir(parents=True, exist_ok=True)
    write_tiff(folder / f"{name}.ome.tif", movie, {"PhysicalSizeX": PIXEL_UM, "PhysicalSizeY": PIXEL_UM, "PhysicalSizeZ": SLICE_UM, "TimeIncrement": INTERVAL_S}, axes="TCZYX")
    write_tiff(folder / f"{name}_truth_labels.tif", outlines, {"dx_um": PIXEL_UM, "dy_um": PIXEL_UM, "dz_um": SLICE_UM, "dt_s": INTERVAL_S}, axes="TZYX", compression="zlib")
    (folder / f"{name}_truth.json").write_text(json.dumps({"movie": name, "look": look, "seed": seed, "touching": touching, "drift_px": drift.tolist(), "frames": truth}))
    print(f"{name}: {len(objects)} mitochondria")


def place_objects(cell, plan, random):
    """
    The mitochondria: resting ones in the cell body and endfoot, and in the process ones that move slowly or fast, touch, split or merge.
    Everything in the process gets its own stretch of it, so that only the fast ones can meet others.
    """
    objects, touching = [], []
    last = plan["frames"] - 1
    seconds, half_time = INTERVAL_S * last, max(2, plan["frames"] // 2)

    def add(kind, at=None, length=1.2, speed=0.0, place=None, first=0, end=last, brightness=1.0):
        objects.append({"id": len(objects) + 1, "kind": kind, "at_um": at, "length": length, "speed": speed, "place": place,
                        "first": first, "last": end, "brightness": brightness, "same_as": None, "direction": np.array([0.0, 1.0, 1.0])})
        return objects[-1]

    slow = plan["motile"] - plan["motile"] // 2
    kinds = ["slow"] * slow + ["fast"] * (plan["motile"] - slow) + [kind for kind in ("touching", "splits", "merges") for _ in range(plan["pairs"])]
    random.shuffle(kinds)
    stretch_um = {"slow": 3.0, "fast": 3.0, "touching": 3.6, "splits": 4.2, "merges": 4.2}
    begin, stretches = cell.leaves_body() + 1.0, []
    for kind in kinds:
        if begin + stretch_um[kind] <= cell.along_um[-1] - 4.5:         # what does not fit is left out
            stretches.append((kind, begin + stretch_um[kind] / 2))
            begin += stretch_um[kind]

    for i in range(plan["resting"]):
        middle, half, share = (cell.body, cell.body_um, 0.7) if i % 2 == 0 else (cell.endfoot, cell.endfoot_um, 0.6)
        while True:
            place = middle + random.uniform(-1, 1, 3) * half * share / VOXEL_UM
            if cell.mask[tuple(np.clip(np.round(place).astype(int), 0, np.array(cell.shape) - 1))]:
                break
        add("resting", place=place, length=random.uniform(0.4, 1.4))
    for kind, at in stretches:
        if kind == "slow":
            length = random.uniform(0.8, 1.6)
            speed = random.choice([-1, 1]) * random.uniform(0.3, 0.9) * (stretch_um["slow"] - length - 1.0) / 2 / seconds
            add("moving", at - speed * seconds / 2, length, speed)
        elif kind == "fast":
            speed = random.choice([-1, 1]) * random.uniform(0.02, 0.15)
            add("moving", at, random.uniform(0.8, 1.6), speed)
        elif kind == "touching":
            pair = [add("touching", at - 0.75), add("touching", at + 0.75, brightness=0.9)]
            touching.append([o["id"] for o in pair])
    for kind, at in stretches:
        if kind == "splits":
            whole = add("whole", at, 2.0, end=half_time - 1)
            speed = min(0.04, 0.9 / max(INTERVAL_S * (last - half_time), 1e-6))
            for side in (-1, 1):
                add("part", at + side * 0.6, 1.0, side * speed, first=half_time)["same_as"] = whole["id"]
    for kind, at in stretches:
        if kind == "merges":
            speed = min(0.04, 0.9 / max(INTERVAL_S * (half_time - 1), 1e-6))
            parts = [add("part", at + side * (0.6 + speed * INTERVAL_S * (half_time - 1)), 1.0, -side * speed, end=half_time - 1) for side in (-1, 1)]
            whole = add("whole", at, 2.0, first=half_time)
            for part in parts:
                part["same_as"] = whole["id"]
    return objects, touching


def add_crowd(objects, cell, random):
    """More resting mitochondria, lying mostly flat, until the cell body and endfoot are as full as in real cells."""
    taken = [o["place"] * VOXEL_UM for o in objects if o["place"] is not None]
    for middle, half in ((cell.body, cell.body_um), (cell.endfoot, cell.endfoot_um)):
        wanted = round(4 / 3 * np.pi * half.prod() * CROWD_PER_100_UM3 / 100)
        for _ in range(wanted * 50):
            offset = random.uniform(-0.9, 0.9, 3)
            place = np.round(middle + offset * half / VOXEL_UM)
            if (offset ** 2).sum() > 0.81 or (place < 1).any() or (place > np.array(cell.shape) - 2).any():
                continue
            if min((np.linalg.norm(place * VOXEL_UM - other) for other in taken), default=np.inf) < CLOSEST_UM:
                continue
            objects.append({**objects[0], "id": len(objects) + 1, "kind": "resting", "place": place, "length": random.uniform(0.4, 1.6),
                            "brightness": 1.0, "direction": random.normal(size=3) * (0.5, 1, 1)})
            taken.append(place * VOXEL_UM)
            wanted -= 1
            if not wanted:
                break


def set_brightness(objects, random):
    for o in objects:
        o["brightness"] *= np.exp(random.normal(0, CONTRAST_SPREAD))
    for o in objects:                                   # splitting or merging does not change the brightness
        if o["same_as"]:
            o["brightness"] = objects[o["same_as"] - 1]["brightness"]


def vary_shapes(objects, cell, random):
    """Other widths, lengths and bends in the same places. Resting mitochondria that would run into another or out of the cell are left out."""
    kept, taken = [], np.zeros(cell.shape, bool)
    for o in objects:
        if o["place"] is None:
            kept.append({**o, "width": random.uniform(*MOVING_WIDTH_UM)})
            continue
        o = {**o, "width": random.uniform(*VARIED_WIDTH_UM), "length": np.exp(random.uniform(*np.log(VARIED_LENGTH_UM))), "bend": random.uniform(0, VARIED_BEND)}
        _, voxels = voxels_of(o, cell, 0)
        own = np.zeros(cell.shape, bool)
        own[tuple(voxels.T)] = True
        if cell.mask[own].mean() > 0.95 and not taken[own].any():
            taken |= ndimage.binary_dilation(own, np.ones((3, 5, 5)))
            kept.append(o)
    return kept


def make_haze(mask, random):
    """Light from the whole cell, uneven and mostly out of focus. The median inside the cell is 1."""
    blur = lambda image, across, depth: ndimage.gaussian_filter(image, (depth / SLICE_UM, across / PIXEL_UM, across / PIXEL_UM), mode="constant")
    patches = blur(random.standard_normal(mask.shape).astype(np.float32), 6.0, 6.0)
    random.standard_normal(mask.shape)                  # not used, but keeps the movies the same as those that S2 was chosen with
    source = np.where(mask, np.exp(patches / patches[mask].std()), 0).astype(np.float32)
    field = sum(share * blur(source, across, depth) for share, across, depth in HAZE_SPREAD)
    return field / np.median(field[mask])


def draw_objects(objects, cell, t):
    """(image, [what is there, with the place in um without drift])"""
    image, present = np.zeros(cell.shape, np.float32), []
    for o in objects:
        if not o["first"] <= t <= o["last"]:
            continue
        place, voxels = voxels_of(o, cell, t)
        image[tuple(voxels.T)] = np.maximum(image[tuple(voxels.T)], o["brightness"])
        present.append({"id": o["id"], "kind": o["kind"], "place_um": (place * VOXEL_UM).tolist(), "volume_um3": len(voxels) * VOXEL_UM.prod()})
    return image, present


def visible_shapes(objects, cell, t):
    """Labels with the ids of the mitochondria. Each reaches to half its own blurred brightness; where two overlap, the brighter light counts."""
    labels, brightest = np.zeros(cell.shape, np.uint16), np.zeros(cell.shape, np.float32)
    margin = np.array([3, 7, 7])
    for o in objects:
        if not o["first"] <= t <= o["last"]:
            continue
        _, voxels = voxels_of(o, cell, t)
        if not len(voxels):
            continue
        low, high = np.maximum(voxels.min(0) - margin, 0), np.minimum(voxels.max(0) + margin + 1, cell.shape)
        light = np.zeros(high - low, np.float32)
        light[tuple((voxels - low).T)] = o["brightness"]
        light = ndimage.gaussian_filter(light, BLUR)
        box = tuple(slice(a, b) for a, b in zip(low, high))
        mine = (light >= light.max() / 2) & (light > brightest[box])
        labels[box][mine], brightest[box][mine] = o["id"], light[mine]
    return labels


def voxels_of(o, cell, t):
    """(place in voxels, the voxels it covers)"""
    place, direction = o["place"], o["direction"]
    if place is None:
        um = np.clip(o["at_um"] + o["speed"] * INTERVAL_S * (t - o["first"]), cell.leaves_body(), cell.along_um[-1] - 1.5)
        place, direction = cell.point(um), cell.direction(um)
    voxels = rod(o["length"], direction, o.get("width", WIDTH_UM), o.get("bend", 0)) + np.round(place).astype(int)
    return place, voxels[((voxels >= 0) & (voxels < cell.shape)).all(axis=1)]


def rod(length, direction, width=WIDTH_UM, bend=0):
    """(n, 3) voxels of a rod with round ends, around 0. With a bend (in radians) it is part of a circle that lies flat."""
    reach = np.ceil((length / 2 + width) / VOXEL_UM).astype(int) + 1
    voxels = np.stack(np.mgrid[tuple(slice(-r, r + 1) for r in reach)], axis=-1).reshape(-1, 3)
    points, unit = voxels * VOXEL_UM, direction / np.linalg.norm(direction)
    if not bend:
        on_axis = np.clip(points @ unit, -length / 2, length / 2)
        return voxels[np.linalg.norm(points - on_axis[:, None] * unit, axis=1) <= width / 2]
    side = np.cross(unit, (1.0, 0, 0))
    side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([0.0, 1.0, 0.0])
    angle, radius = np.linspace(-bend / 2, bend / 2, 40)[:, None], length / bend
    line = radius * (np.sin(angle) * unit + (1 - np.cos(angle)) * side)
    line -= line.mean(axis=0)
    return voxels[cKDTree(line).query(points)[0] <= width / 2]


def expose(light, background, random):
    """
    The camera image of this light, in counts. Each slice gets the noise of a real slice without cells, which has everything a
    formula would miss. The noise of the additional light is added: photons arrive at random.
    """
    values, level = (np.asarray(background[k], np.float64)[:, :light.shape[1], :light.shape[2]] for k in ("values", "level"))
    pick = random.integers(0, len(values), len(light))
    expected = (DARKEST + np.maximum(light, 0)).astype(np.float64)
    photons = np.maximum(expected - level[pick], 0) / s2.CAMERA_GAIN
    return (expected + (values[pick] - level[pick]) + s2.CAMERA_GAIN * (random.poisson(photons) - photons)).astype(np.float32)


def collect_background(movie, first_frame, frames=10):
    """For every small square of the image, the darkest and flattest slices of these frames, and their brightness without noise."""
    reader = FrameReader(movie)
    raw = np.stack([reader.read(t) for t in range(first_frame, first_frame + frames)]).astype(np.float32)
    level = np.stack([ndimage.gaussian_filter((raw.sum(0) - image) / (frames - 1), (0, 1, 1)) for image in raw])
    height, width = raw.shape[2:]
    background = {"values": np.zeros((TILE_SLICES, height, width), np.float32), "level": np.zeros((TILE_SLICES, height, width), np.float32)}
    for y in range(0, height, TILE_PX):
        for x in range(0, width, TILE_PX):
            box = (..., slice(y, y + TILE_PX), slice(x, x + TILE_PX))
            tiles = level[box].reshape(-1, *level[box].shape[2:])
            darkest = np.argsort(tiles.max(axis=(1, 2)))[:TILE_SLICES]
            if tiles[darkest[-1]].max() > s2.CAMERA_ZERO + 12:
                raise SystemExit(f"[ERROR] too few slices without cells around ({y}, {x})")
            background["values"][box], background["level"][box] = raw[box].reshape(tiles.shape)[darkest], tiles[darkest]
    return background


# ---------------------------------------------------------------- scoring

def score_all(movies, pipeline):
    totals = {}
    for path in sorted(movies.glob("*_truth.json")):
        truth = json.loads(path.read_text())
        labels = next(pipeline.rglob(f"{truth['movie']}_mito_labels.tif"))
        check_method(labels, "S0")
        recording = Recording(movies / f"{truth['movie']}.ome.tif", labels.parent)
        for method, found in find_in_movie(recording, labels).items():
            total = totals.setdefault((truth["look"], method), dict.fromkeys(("right", "objects", "real", "crowded", "crowded_right", "pairs", "pairs_right"), 0))
            for key, n in score_movie(truth, found).items():
                total[key] += n
    print(f"{'':20}{'F1':>10}{'precision':>10}{'recall':>10}{'crowded':>10}{'touching':>10}")
    shares = {key: [2 * n["right"] / (n["objects"] + n["real"]), n["right"] / max(n["objects"], 1), n["right"] / n["real"],
                    n["crowded_right"] / max(n["crowded"], 1), n["pairs_right"] / max(n["pairs"], 1)] for key, n in totals.items()}
    for method in ("S0", "S2"):
        mine = {look: values for (look, m), values in shares.items() if m == method}
        for look, values in {**mine, "all looks": np.mean(list(mine.values()), axis=0)}.items():
            print(f"{method}  {look:16}" + "".join(f"{v:10.3f}" for v in values))


def find_in_movie(recording, labels):
    """{method: [places in um for each frame]}, without drift."""
    everything = range(recording.n_frames)
    part = recording.load(everything, hot_pixels=[])
    noise = s2.measure_noise(part.raw, part.cells, recording.voxel_um)
    reader = FrameReader(labels)
    return {"S0": [(centres(numbered(reader.read(t))) + recording.crop) * recording.voxel_um for t in everything],
            "S2": [(centres(s2.find_objects(part.raw[t], part.cells[t], noise, recording.voxel_um)) + part.corner + recording.drift[t]) * recording.voxel_um
                   for t in everything]}


def score_movie(truth, found):
    n = dict.fromkeys(("right", "objects", "real", "crowded", "crowded_right", "pairs", "pairs_right"), 0)
    for present, places in zip(truth["frames"], found):
        real = np.array([o["place_um"] for o in present])
        right = np.zeros(len(real), bool)
        right[pair_up(real, places)[0]] = True
        apart = np.linalg.norm(real[:, None] - real[None], axis=2) + 1e9 * np.eye(len(real))
        crowded = apart.min(axis=1) < 2.0
        number = {o["id"]: i for i, o in enumerate(present)}
        pairs = [right[[number[a], number[b]]].all() for a, b in truth["touching"]]
        for key, value in (("right", right.sum()), ("objects", len(places)), ("real", len(real)), ("crowded", crowded.sum()),
                           ("crowded_right", (crowded & right).sum()), ("pairs", len(pairs)), ("pairs_right", sum(pairs))):
            n[key] += int(value)
    return n


if __name__ == "__main__":
    main()
