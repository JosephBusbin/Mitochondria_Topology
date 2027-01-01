#!/usr/bin/env python3
"""
A table and two figures from the results of count_objects.py.

  python tda/report.py --results DIR --out DIR

  summary.csv            one line per recording. S0 is the pipeline's default method, S2 the other one
  counts_over_time.png   objects per frame. Grey lines: the alignment failed in that frame
  found_again.png        how many objects of a frame are there again in the next, and how many would be by chance

How to read "found again": it shows that objects are repeatable, not that they are mitochondria. It falls when frames are further
apart, and in small cells the share by chance is a little too low. The first and last fifth of the frames are given separately
("start", "end"): if the contrast falls together with the number of objects, the dye is probably fading and no mitochondria are lost.
S0 gains a little in this comparison, because it also searches just outside the cell mask and builds on the frame before.
"""

# ------------------------------------------------------------------ settings you can tune
DIM_COUNTS = 32             # below this contrast many mitochondria are missed
THICK_SLICES_UM = 1.9       # from this slice distance on, a shift by a single slice already counts as "not found again"
FEW_PAIRS = 3               # with fewer pairs of frames, "found again" means little
FIGURE_COLUMNS = 5
# ---------------------------------------------------------------------------------------

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CONDITIONS = Path(__file__).resolve().parents[1] / "config" / "movie_conditions.csv"
METHODS = {"S2": ("S2", "#257de0"), "S0": ("S0 (default)", "#f47230")}
INK, MUTED, LIGHT = "#191919", "#666666", "#e6e6e6"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = sorted((json.loads(path.read_text()) for path in args.results.glob("no*.json")), key=number)
    if len({r["code"] for r in results}) > 1:
        print("[WARN] these results were made with different versions of the code")
    with open(CONDITIONS, newline="") as f:
        conditions = {int(row["number"]): row for row in csv.DictReader(f)}
    rows = [summary(r, conditions.get(number(r), {})) for r in results]

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "summary.csv", "w", newline="") as f:
        table = csv.DictWriter(f, max(rows, key=len), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    counts_over_time(results, args.out / "counts_over_time.png")
    found_again(results, rows, args.out / "found_again.png")
    print(f"{len(rows)} recordings -> {args.out}")


def number(result):
    return int(re.search(r"\d+", result["label"])[0])


def summary(result, conditions):
    row = {"number": number(result), "movie": result["movie"], "frames": result["n_frames"], "jump_frames": len(result["jump_frames"]),
           "interval_s": round(result["interval_s"], 1), "cell_um3": round(result["cell_um3"]), "outline": conditions.get("outline", "")}
    for method in METHODS:
        frames, pairs = ([line for line in result[what] if line["method"] == method] for what in ("frames", "pairs"))
        if not frames:
            continue
        counts = [f["objects"] for f in frames]
        row.update(quartiles(f"{method}_count", counts))
        row[f"{method}_per_100um3"] = middle([f["per_100um3"] for f in frames])
        row.update(quartiles(f"{method}_found_again_pct", [100 * p["found"] for p in pairs]))
        row[f"{method}_by_chance_pct"] = middle([100 * p["by_chance"] for p in pairs])
        row[f"{method}_pairs"] = len(pairs)
        row[f"{method}_count_start"], row[f"{method}_count_end"] = start_and_end(counts)
        if method == "S2":
            contrast = [f["contrast"] for f in frames]
            row["S2_spacing_um"], row["contrast"] = middle([f["spacing_um"] for f in frames]), middle(contrast)
            row["contrast_start"], row["contrast_end"] = start_and_end(contrast)
            empty = counts.count(0)
    row["remarks"] = "; ".join(text for true, text in (
        (not row["contrast"] >= DIM_COUNTS, "dim, count too low"), (result["voxel_um"][0] > THICK_SLICES_UM, "slices far apart"),
        (empty, f"{empty} frames without objects"), (row["S2_pairs"] < FEW_PAIRS, "few pairs of frames"),
        (conditions.get("note"), conditions.get("note"))) if true)
    return row


def middle(values):
    values = [v for v in values if np.isfinite(v)]
    return round(float(np.median(values)), 3) if values else float("nan")


def quartiles(name, values):
    low, mid, high = np.percentile(values, (25, 50, 75)) if values else (np.nan,) * 3
    return {name: round(float(mid), 3), f"{name}_low": round(float(low), 3), f"{name}_high": round(float(high), 3)}


def start_and_end(values):
    n = max(1, len(values) // 5)
    return middle(values[:n]), middle(values[-n:])


# ---------------------------------------------------------------- figures

def counts_over_time(results, path):
    columns = min(FIGURE_COLUMNS, len(results))
    lines = -(-len(results) // columns)
    figure, axes = plt.subplots(lines, columns, figsize=(3.1 * columns, 2.2 * lines + 0.9), squeeze=False)
    for axis in axes.ravel()[len(results):]:
        axis.set_visible(False)
    for axis, result in zip(axes.ravel(), results):
        minutes = result["interval_s"] / 60
        for method, (name, colour) in reversed(METHODS.items()):
            line = [(f["t"] * minutes, f["objects"]) for f in result["frames"] if f["method"] == method]
            if line:
                axis.plot(*zip(*line), color=colour, lw=2, label=name)
        for t in result["jump_frames"]:
            axis.axvline(t * minutes, color=MUTED, lw=0.6, alpha=0.5, zorder=0)
        axis.set_title(f"no. {number(result)}", fontsize=9, color=INK, loc="left")
        axis.set_ylim(bottom=0)
        style(axis, "y")
    figure.supxlabel("time (min); thin grey lines: alignment jumps", fontsize=9, color=INK)
    figure.supylabel("objects in the cell", fontsize=9, color=INK)
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles[::-1], names[::-1], loc="upper right", ncol=2, frameon=False, fontsize=9)
    figure.suptitle("Mitochondria found in every frame", fontsize=11, color=INK, x=0.01, ha="left")
    save(figure, path, top=0.99)


def found_again(results, rows, path):
    figure, axis = plt.subplots(figsize=(7.5, 0.3 * len(rows) + 1.6))
    y = np.arange(len(rows))[::-1]
    measured = [method for method in METHODS if any(f"{method}_found_again_pct" in row for row in rows)]
    for offset, method in zip((0.14, -0.14) if len(measured) > 1 else (0,), measured):
        name, colour = METHODS[method]
        column = lambda what: [row.get(f"{method}_{what}", np.nan) for row in rows]
        axis.hlines(y + offset, column("found_again_pct_low"), column("found_again_pct_high"), color=colour, lw=2, alpha=0.6)
        axis.plot(column("found_again_pct"), y + offset, "o", ms=7, color=colour, mec="white", mew=1, label=name)
        axis.plot(column("by_chance_pct"), y + offset, "|", ms=7, color=MUTED, label="by chance" if method == "S2" else None)
    axis.set_yticks(y, [f"no. {row['number']} ({row['interval_s']:g} s)" for row in rows])
    axis.set_xlim(0, 100)
    axis.set_ylim(-0.7, len(rows) - 0.3)
    axis.set_xlabel("objects found again in the next frame (%), median and middle half", fontsize=9, color=INK)
    style(axis, "x")
    figure.legend(loc="upper right", ncol=3, frameon=False, fontsize=8)
    save(figure, path, top=1 - 0.35 / figure.get_figheight())


def style(axis, grid):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(MUTED)
    axis.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    axis.grid(axis=grid, color=LIGHT, lw=0.8)
    axis.set_axisbelow(True)


def save(figure, path, top):
    figure.tight_layout(rect=(0, 0, 1, top))
    figure.savefig(path, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
