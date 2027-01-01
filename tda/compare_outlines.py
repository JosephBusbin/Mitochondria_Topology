#!/usr/bin/env python3
"""
Compares the outlines of outlines.py with S2's present one ("core"), each with several settings (VARIANTS).

  python tda/compare_outlines.py movies    --movies DIR --pipeline STAGE4_WORK_DIR --name dim_varied_seed1 --out DIR
  python tda/compare_outlines.py recording --label no1 --list recordings.tsv --compare STAGE4_WORK_DIR --out DIR

The objects are always those that S2 finds. Only their outlines differ, and all but "keep all" lose some small ones (SMALL_UM3). Both write NAME.json with one line for each variant.

movies      made-up movies, where the true shape is known. For mitochondria that were found:
              volume    found / true (1 = right)
              overlap   Dice, 1 = perfect
              spill     share of the outline that lies more than one voxel outside the true shape
              f1        from the centres, as in benchmark.py
              false     share of the volume that belongs to objects without a mitochondrion
recording   real recordings, in FRAMES successive calm frames:
              to_s0     volume compared with the pipeline's object, for mitochondria that both found
              rim       how bright the added part is: 0 = like the surroundings, 1 = like the core. Share_dark: objects with a rim below 0.2
              change    how much the volume of an object differs from one frame to the next (median of |ln|)
              again     share of the objects that are there again in the next frame, and the share to expect by chance
            Also saves the outlines of the calmest frame (NAME_calm.npz) and of the first of these frames (NAME_other.npz) for outline_pictures.py.
"""

# ------------------------------------------------------------------ settings you can tune
VARIANTS = {
    "core": ("core", {}),
    "majority keep all": ("majority", {"SMALL_UM3": 0}),
    "majority": ("majority", {})}
FRAMES = 8
DARK_RIM = 0.2
# ---------------------------------------------------------------------------------------

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

import outlines
import s2
from count_objects import numbered, pipeline_labels
from matching import centres, found_again, pair_up, share_seen
from recording import FrameReader, Recording

NEIGHBOURS = np.ones((3, 3, 3), bool)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("movies")
    p.add_argument("--movies", type=Path, required=True)
    p.add_argument("--pipeline", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("recording")
    p.add_argument("--label", required=True)
    p.add_argument("--list", type=Path, required=True)
    p.add_argument("--compare", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "movies":
        name, result = args.name, score_movie(args.movies, args.pipeline, args.name)
    else:
        name, result = args.label, measure_recording(args)
    (args.out / f"{name}.json").write_text(json.dumps(result, indent=1))


def scenes(recording, frames, probabilities, hot_pixels):
    """(frame, scene, middles of the objects in um without drift, box of the scene in the whole image) for each frame."""
    calm = recording.around(recording.calm_frame())
    part = recording.load(calm, hot_pixels)
    noise = s2.measure_noise(part.raw, part.cells, recording.voxel_um)
    part = recording.load(frames, hot_pixels)
    box = tuple(slice(int(c), int(c) + n) for c, n in zip(part.corner, part.raw.shape[1:]))
    whole = recording.movie.read(0).shape
    cores = [s2.find_objects(raw, cell, noise, recording.voxel_um).astype(np.int32) for raw, cell in zip(part.raw, part.cells)]
    places = [(centres(labels) + [side.start for side in box] + recording.drift[t]) * recording.voxel_um for labels, t in zip(cores, frames)]
    for i, t in enumerate(frames):
        seen = share_seen(places[i], places[max(i - 1, 0):i] + places[i + 1:i + 2])
        probability = recording.onto_raw(probabilities.read(t), t, whole)[box]
        yield t, outlines.Scene(part.raw[i], part.cells[i], cores[i], recording.voxel_um, probability, seen), places[i], box


def draw_all(scene):
    drawn, usual = {}, dict(vars(outlines))
    for name, (method, settings) in VARIANTS.items():
        vars(outlines).update(settings)
        drawn[name] = scene.cores if method == "core" else outlines.draw(scene, method)
        vars(outlines).update({key: usual[key] for key in settings})
    return drawn


# ---------------------------------------------------------------- made-up movies

def score_movie(movies, pipeline, name):
    truth = json.loads((movies / f"{name}_truth.json").read_text())
    shapes = FrameReader(movies / f"{name}_truth_labels.tif")
    probabilities = next(pipeline.rglob(f"{name}_Probabilities.tif"))
    recording = Recording(movies / f"{name}.ome.tif", probabilities.parent)
    lines = {variant: {"volume": [], "overlap": [], "spill": [], "right": 0, "objects": 0, "real": 0, "false": 0, "all": 0} for variant in VARIANTS}
    for t, scene, _, box in scenes(recording, range(recording.n_frames), FrameReader(probabilities), []):
        true = shapes.read(t)[box].astype(np.int32)
        pairs, false = on_mitochondria(scene.cores, true)
        real = np.array([o["place_um"] for o in truth["frames"][t]])
        for variant, labels in draw_all(scene).items():
            line = lines[variant]
            for n, mitochondrion in [pair for pair in pairs if (labels == pair[0]).any()]:
                for key, value in zip(("volume", "overlap", "spill"), compare_shapes(labels == n, true == mitochondrion)):
                    line[key].append(value)
            sizes = np.bincount(labels.ravel(), minlength=scene.cores.max() + 1)
            here = kept(labels, scene.cores.max())
            places = (places_of(labels, scene.cores.max())[here] + [side.start for side in box] + recording.drift[t]) * recording.voxel_um
            line["right"] += len(pair_up(real, places)[0])
            line["objects"] += len(places)
            line["real"] += len(real)
            line["false"] += int(sizes[false].sum())
            line["all"] += int(sizes[1:].sum())
    return {"movie": name, "look": truth["look"], "variants": lines}


def on_mitochondria(cores, true):
    """([(object, the mitochondrion it lies on)], [objects that lie on none]). For each mitochondrion only the object with most of it."""
    best, false = {}, []
    for n in range(1, cores.max() + 1):
        inside = np.bincount(true[cores == n])
        inside[0] = 0
        if len(inside) < 2 or 2 * inside.max() < (cores == n).sum():
            false.append(n)
            continue
        mitochondrion = int(inside.argmax())
        best[mitochondrion] = max(best.get(mitochondrion, (0, 0)), (int(inside.max()), n))
    return [(n, mitochondrion) for mitochondrion, (_, n) in best.items()], false


def kept(labels, count):
    """Which of the objects 1..count are still there."""
    return np.bincount(labels.ravel(), minlength=count + 1)[1:] > 0


def places_of(labels, count):
    """The middle of each object 1..count, in voxels; nan for those that were removed."""
    places = np.full((count, 3), np.nan)
    here = kept(labels, count)
    if here.any():
        places[here] = ndimage.center_of_mass(labels > 0, labels, np.flatnonzero(here) + 1)
    return places


def compare_shapes(found, true):
    near = ndimage.binary_dilation(true, NEIGHBOURS)
    return (float(found.sum() / true.sum()), float(2 * (found & true).sum() / (found.sum() + true.sum())), float((found & ~near).sum() / found.sum()))


# ---------------------------------------------------------------- real recordings

def measure_recording(args):
    _, movie, folder = next(line.split("\t")[:3] for line in args.list.read_text().splitlines() if line.startswith(f"{args.label}\t"))
    recording = Recording(movie, folder)
    s0_file = pipeline_labels(recording, args.compare)
    probabilities = FrameReader(s0_file.with_name(f"{recording.name}_Probabilities.tif"))
    s0_labels, whole = FrameReader(s0_file), recording.movie.read(0).shape
    calm = recording.calm_frame()
    hot = recording.hot_pixels(recording.around(calm))
    lines = {variant: {"objects": [], "volumes": [], "to_s0": [], "rim": [], "change": [], "again": [], "chance": []} for variant in VARIANTS}
    before, frames = None, recording.around(calm, FRAMES)
    for t, scene, places, box in scenes(recording, frames, probabilities, hot):
        s0 = numbered(recording.onto_raw(numbered(s0_labels.read(t)), t, whole)[box])
        drawn = draw_all(scene)
        middles = centres(scene.cores) * recording.voxel_um
        same = pair_up(middles, centres(s0) * recording.voxel_um)
        s0_sizes = np.bincount(s0.ravel())[1:]
        again = pair_up(before[0], places) if before else None
        around = surroundings(scene, drawn)
        sizes = {variant: np.bincount(labels.ravel(), minlength=len(middles) + 1)[1:] for variant, labels in drawn.items()}
        for variant, labels in drawn.items():
            line = lines[variant]
            size, here = sizes[variant], sizes[variant] > 0
            line["objects"].append(int(here.sum()))
            line["volumes"] += (size[here] * recording.voxel_um.prod()).round(3).tolist()
            line["to_s0"] += (size[same[0]] / s0_sizes[same[1]])[here[same[0]]].round(3).tolist()
            line["rim"] += rim_brightness(scene, labels, around)
            if again:
                earlier = before[1][variant]
                both = here[again[1]] & (earlier[again[0]] > 0)
                line["change"] += np.abs(np.log(size[again[1]][both] / earlier[again[0]][both])).round(3).tolist()
                for key, share in zip(("again", "chance"), found_again(before[0][earlier > 0], places[here])):
                    line[key].append(round(share, 3))
        before = places, sizes
        for name in [name for name, frame in (("calm", calm), ("other", frames[0])) if frame == t]:
            low = [side.start for side in box]
            np.savez_compressed(args.out / f"{args.label}_{name}.npz", raw=scene.raw, t=t, corner=low, voxel_um=recording.voxel_um, S0=s0.astype(np.uint16),
                                **{variant: labels.astype(np.uint16) for variant, labels in drawn.items()})
    return {"label": args.label, "s0_objects": int(s0.max()), "variants": lines}


def surroundings(scene, drawn):
    """Brightness around each core, 3 to 6 pixels away from it and outside of every outline."""
    free = np.logical_and.reduce([labels == 0 for labels in drawn.values()])
    image = outlines.smooth(scene.raw, outlines.SMOOTH_PX)
    values = []
    for n, box in enumerate(ndimage.find_objects(scene.cores), start=1):
        box = (box[0], *(slice(max(side.start - 8, 0), side.stop + 8) for side in box[1:]))
        ring = free[box]
        values.append(float(np.median(image[box][ring])) if ring.sum() > 5 else float("nan"))
    return values


def rim_brightness(scene, labels, around):
    image = outlines.smooth(scene.raw, outlines.SMOOTH_PX)
    result = []
    for n, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        mine, core = labels[box] == n, scene.cores[box] == n
        rim = mine & ~core
        if rim.any() and np.isfinite(around[n - 1]):
            result.append(round(float((image[box][rim].mean() - around[n - 1]) / (image[box][core].mean() - around[n - 1])), 3))
    return result


if __name__ == "__main__":
    main()
