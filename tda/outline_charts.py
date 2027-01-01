#!/usr/bin/env python3
"""
Tables and charts of what compare_outlines.py has measured.

  python tda/outline_charts.py --movies DIR [DIR ...] --recordings DIR --show core edge majority --out DIR

movies.csv, movies.png           made-up movies: one line for thin rods and one for varied shapes, all looks together
recordings.csv, recordings.png   real recordings: one line for each recording and variant
The tables hold all variants, the charts those named with --show. The measures are explained in compare_outlines.py.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from compare_outlines import DARK_RIM
from report import INK, LIGHT, MUTED, save, style

SHAPES = {"thin": ("thin rods, 0.45 um", "#257de0"), "varied": ("varied shapes, 0.45-1.5 um", "#f47230")}
# measure: (title, where it would be ideal)
MOVIE_CHART = {"volume": ("volume: found / true (median)", 1), "overlap": ("overlap with the true shape", 1), "spill": ("spill outside the true shape", 0), "f1": ("F1 of the centres", 1)}
RECORDING_CHART = {"kept": ("objects compared with S2 today", 1), "volume_um3": ("volume of an object (um3)", None), "to_s0": ("volume compared with S0", 1),
                   "change": ("change from frame to frame", 0), "again": ("found again in the next frame", 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--movies", type=Path, nargs="+", required=True)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--show", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    movies = movie_rows([json.loads(file.read_text()) for folder in args.movies for file in sorted(folder.glob("*.json"))])
    recordings = recording_rows([json.loads(file.read_text()) for file in sorted(args.recordings.glob("*.json"))])
    for name, rows in (("movies", movies), ("recordings", recordings)):
        with open(args.out / f"{name}.csv", "w", newline="") as f:
            table = csv.DictWriter(f, rows[0])
            table.writeheader()
            table.writerows(rows)
    movie_chart(movies, args.show, args.out / "movies.png")
    recording_chart(recordings, args.show, args.out / "recordings.png")


def movie_rows(results):
    rows = []
    for shapes in SHAPES:
        chosen = [result["variants"] for result in results if ("varied" in result["movie"]) == (shapes == "varied")]
        for variant in chosen[0] if chosen else ():
            lines = [variants[variant] for variants in chosen]
            pooled = lambda key: [value for line in lines for value in line[key]]
            total = lambda key: sum(line[key] for line in lines)
            rows.append({"shapes": shapes, "variant": variant, "movies": len(lines), "volume": rounded(np.median(pooled("volume"))), "overlap": rounded(np.mean(pooled("overlap"))),
                         "spill": rounded(np.mean(pooled("spill"))), "f1": rounded(2 * total("right") / (total("objects") + total("real"))),
                         "false": rounded(total("false") / total("all"))})
    return rows


def recording_rows(results):
    return [{"label": result["label"], "variant": variant, "objects": rounded(np.median(line["objects"])),
             "kept": rounded(sum(line["objects"]) / sum(result["variants"]["core"]["objects"])), "volume_um3": middle(line["volumes"]),
             "to_s0": middle(line["to_s0"]), "rim": middle(line["rim"]), "dark": rounded(np.mean(np.array(line["rim"]) < DARK_RIM)) if line["rim"] else "",
             "change": middle(line["change"]), "again": middle(line["again"]), "chance": middle(line["chance"])} for result in results for variant, line in result["variants"].items()]


def middle(values):
    return rounded(np.median(values)) if values else ""


def rounded(value):
    return round(float(value), 3)


# ---------------------------------------------------------------- charts

def movie_chart(rows, show, path):
    figure, axes = frame(show, MOVIE_CHART)
    for axis, measure in zip(axes, MOVIE_CHART):
        for shapes, (name, colour) in SHAPES.items():
            values = {row["variant"]: row[measure] for row in rows if row["shapes"] == shapes}
            if values:
                axis.plot([values[variant] for variant in show], range(len(show)), "o", ms=8, color=colour, mec="white", mew=1, label=name)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, fontsize=9)
    finish(figure, "Made-up movies, where the true shape is known. Dashed: ideal", path)


def recording_chart(rows, show, path):
    figure, axes = frame(show, RECORDING_CHART)
    for axis, measure in zip(axes, RECORDING_CHART):
        for y, variant in enumerate(show):
            values = [row[measure] for row in rows if row["variant"] == variant and row[measure] != ""]
            if values:
                axis.plot(values, np.full(len(values), y), "o", ms=5, color=MUTED, alpha=0.35, mew=0, label="one recording" if y == 0 else None)
                axis.plot(np.median(values), y, "D", ms=8, color="#257de0", mec="white", mew=1, label="median" if y == 0 else None)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, fontsize=9)
    finish(figure, "Real recordings, 8 frames of each. Dashed: as many as today; same volume as S0; no change; all", path)


def frame(show, measures):
    figure, axes = plt.subplots(1, len(measures), figsize=(3.2 * len(measures) + 1, 0.38 * len(show) + 1.6), sharey=True)
    for axis, (title, ideal) in zip(axes, measures.values()):
        axis.set_title(title, fontsize=9, color=INK, loc="left")
        if ideal is not None:
            axis.axvline(ideal, color=MUTED, lw=1, ls="--", zorder=0)
        style(axis, "both")
        axis.grid(axis="y", color=LIGHT, lw=0.5)
    axes[0].set_yticks(range(len(show)), ["S2 today" if name == "core" else name for name in show])
    axes[0].set_ylim(len(show) - 0.4, -0.6)
    return figure, axes


def finish(figure, title, path):
    figure.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    save(figure, path, top=0.97)


if __name__ == "__main__":
    main()
