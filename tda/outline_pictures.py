#!/usr/bin/env python3
"""
Pictures of the outlines that compare_outlines.py has saved, for comparing the methods by eye.

  python tda/outline_pictures.py --saved DIR --label no1 --show edge "majority 3of4" --out DIR [--beside majority] [--sheet all_methods] [--frame other]
  python tda/outline_pictures.py --saved DIR --label no1 --show majority --out DIR --blind [--frame other]

Writes one sheet for each method (METHOD/no1.png): image alone, pipeline (S0), S2 at present (core), the methods of --beside, the
method. And one sheet with all methods side by side (all_methods/no1.png). The places, slices and grey scale are the same in all of
them, and an object of S2 has the same colour everywhere. A red cross marks an object that the method has removed. Sheets with removed
objects also show the places where most of them were.

--blind writes one sheet only, for a fair judgement: the methods are called A, B, C and the places are mixed. Which is which is written
to no40_key.json: open it only afterwards.
"""

# ------------------------------------------------------------------ settings you can tune
REMOVAL_PLACES = 3
# ---------------------------------------------------------------------------------------

import argparse
import json
import zlib
from pathlib import Path

import cv2
import numpy as np

import pictures
from matching import centres


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--saved", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--show", nargs="+", required=True)
    parser.add_argument("--beside", nargs="*", default=[])
    parser.add_argument("--sheet", default="all_methods")
    parser.add_argument("--frame", choices=("calm", "other"), default="calm")
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    saved = np.load(args.saved / f"{args.label}_{args.frame}.npz")
    voxel_um = saved["voxel_um"]
    present = {name: saved[key].astype(np.int32) for name, key in [("S0", "S0"), ("S2 today", "core"), *((name, name) for name in args.beside)]}
    places = pictures.choose_places({"S0": present["S0"], "S2": present["S2 today"]}, voxel_um)
    new = {name: saved[name].astype(np.int32) for name in args.show}
    head = f"{args.label}, frame {int(saved['t'])}. One side of a picture: {pictures.WINDOW_PX * voxel_um[2]:.0f} um"
    if args.blind:
        blind_sheet(args.out, args.label, head, saved["raw"], {**present, **new}, places)
        return
    for name, labels in new.items():
        save(args.out / name.replace(" ", "_") / f"{args.label}.png", head, saved["raw"], {**present, name: labels}, places, voxel_um)
    save(args.out / args.sheet / f"{args.label}.png", head, saved["raw"], {**present, **new}, places, voxel_um)
    print(f"{args.label}: {len(places)} places, {len(new)} methods")


def save(path, head, raw, labels, places, voxel_um):
    names = {name: f"{name}: {len(np.unique(image)) - 1} obj., {typical_volume(image, voxel_um):.2f} um3" for name, image in labels.items()}
    found, middles = np.unique(labels["S2 today"])[1:], centres(labels["S2 today"])
    removed = {name: middles[~np.isin(found, image)] for name, image in labels.items() if name != "S0"}
    everywhere = np.unique(np.vstack(list(removed.values())), axis=0)
    sheet = np.vstack([pictures.draw_place(raw, labels, names, title, points, removed) for title, points in places + removal_places(everywhere, raw.shape[1:])])
    line = np.full((34, sheet.shape[1], 3), 255, np.uint8)
    pictures.write(line, f"{head}. Beside a method: its objects in this frame, and their typical (median) volume. Red cross: object removed", (6, 22))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack([line, sheet]))


def blind_sheet(folder, label, head, raw, labels, places):
    random = np.random.default_rng(zlib.crc32(f"{label} blind outlines".encode()))         # the same for a recording every time
    key = dict(zip("ABC", (str(name) for name in random.permutation(list(labels)))))
    colours = {name: np.append(0, 1 + random.permutation(max(180, image.max()))) for name, image in labels.items()}      # S2's objects have the same numbers in two methods
    mixed = {letter: colours[name][labels[name]] for letter, name in key.items()}
    rows = [pictures.draw_place(raw, mixed, {letter: letter for letter in key}, f"place {i}", places[n][1]) for i, n in enumerate(random.permutation(len(places)), start=1)]
    line = np.full((34, rows[0].shape[1], 3), 255, np.uint8)
    pictures.write(line, head, (6, 22))
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f"{label}.png"), np.vstack([line, *rows]))
    (folder / f"{label}_key.json").write_text(json.dumps(key))


def removal_places(removed, shape):
    places = []
    while len(removed) and len(places) < REMOVAL_PLACES:
        inside = pictures.window(removed, shape)[2]
        places.append((f"most removed, {len(places) + 1}", removed[inside]))
        removed = removed[~inside]
    return places


def typical_volume(labels, voxel_um):
    sizes = np.bincount(labels.ravel())[1:]
    return float(np.median(sizes[sizes > 0]) * voxel_um.prod()) if (sizes > 0).any() else 0.0


if __name__ == "__main__":
    main()
