#!/usr/bin/env python3
"""
Describe the mitochondria of a finished run: one value per recording and measure, summaries, and three figures.

Reads  --results      the run's results folder (from aggregate.py, with the manual review)
       --conditions   config/movie_conditions.csv, one line per recording:
                        copy_of     a processed copy of that recording: left out of all summaries
                        outline     what the cell mask holds: whole_cell, part_of_cell, several_cells, unclear
                        cell_body   whether the cell body was found, judged by eye: right, too big, wrong, or empty
                        same_cell   recordings with the same text show one cell and are averaged first
                        group       recordings to compare, for example treated and control. Empty or "other": no group
                        main_set    y or n: your decision, goes before the verdicts of the review. Empty: the review decides
                        note        "also green": the other label is green too and may show up as mitochondria
Writes to --out-dir:
  per_movie.csv      every measure of every recording
  summary.csv        median, quartiles and range for the main set and for parts of it
  whole_set.png, mitolandscape.png (where the mitochondria sit along each cell, if there are whole cells)
  exploratory.csv, exploratory.png    the same for each group, if the table of recordings names any

The measures (each track counts once)
  volume_um3, length_um   size and length of a mitochondrion
  dot_pct                 share of small dots (under 1 um long)
  moved_um_per_min        distance sideways between two positions about a minute apart, minus what the whole frame moved.
                          Empty if the time between frames does not allow it
  moving_pct              share of those steps that are longer than MOVING_UM
  objects_per_frame, mito_volume_um3    per cell, so only where the mask holds one whole cell
  soma_distance_um, in_body_pct, away_pct    place in the cell, only where the cell body was found correctly.
                          away_pct: of the steps toward or away from the cell body, how many go away; 50 = no preference
  alignment_jumps         frames that are out of line with their neighbours. They about double the movement measured,
                          so the figures show movement only for recordings without any
"""

# ------------------------------------------------------------------ settings you can tune
STEP_S = 60                 # movement is measured over steps of about this many seconds ...
STEP_RANGE_S = (45, 75)     # ... and only if a step within these limits is possible
MOVING_UM = 1.2             # a longer step counts as moving
ALONG_UM = 0.6              # a step toward or away from the cell body must change the distance by more than this
MIN_STEPS = 20              # with fewer such steps away_pct stays empty
LANDSCAPE_STEP_UM = 5       # width of the bars in mitolandscape.png
# ---------------------------------------------------------------------------------------

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from align_frames import jump_frames
from drawing import BLUE, GRID, INK, MUTED, ORANGE, WHITE, dot_chart, font, ticks

MEASURES = [("volume_um3", "Size of one mitochondrion", "µm³"),
            ("length_um", "Length of one mitochondrion", "µm"),
            ("dot_pct", "Small dots (under 1 µm long)", "% of mitochondria"),
            ("moved_um_per_min", "Distance moved in one minute", "µm"),
            ("moving_pct", "Moving (over 1.2 µm in a minute)", "% of one-minute steps")]
MOVEMENT = ("moved_um_per_min", "moving_pct")
CELL_MEASURES = [("objects_per_frame", "Mitochondria per cell", "objects per frame"),
                 ("mito_volume_um3", "Total mitochondrial volume", "µm³ per cell")]
PLACE_MEASURES = [("soma_distance_um", "Distance from the cell body", "µm"),
                  ("in_body_pct", "Inside the cell body", "% of mitochondria"),
                  ("away_pct", "Moving away from the cell body", "% of moving steps; 50 = no preference")]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--conditions", type=Path, default=Path(__file__).resolve().parents[1] / "config/movie_conditions.csv")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    recordings, distances = measure_recordings(args.results, args.conditions)
    recordings.round(4).to_csv(out / "per_movie.csv", index=False)
    kept = recordings[recordings.copy_of == ""]
    main_set = kept[kept.main_set == "y"]
    steady = main_set[main_set.alignment_jumps == 0]
    whole = main_set[main_set.outline == "whole_cell"]
    placed = whole[whole.cell_body == "right"]
    cells, placed_cells = one_line_per_cell(whole), one_line_per_cell(placed)

    summary = pd.DataFrame([line for part, name, measures in (
        (main_set, "main set", MEASURES),
        (kept, "all kept", MEASURES),
        (main_set[main_set.z_step_um == 1.0], "main set, 1 um Z step", MEASURES),
        (main_set[main_set.also_green == ""], "main set, without the also-green movies", MEASURES),
        (steady, "main set, steady alignment", MEASURES),
        (cells, "whole cells (one value per cell)", MEASURES + CELL_MEASURES),
        (placed_cells, "whole cells, cell body confirmed (one value per cell)", PLACE_MEASURES),
    ) for line in summarise(part, name, measures)])
    summary.to_csv(out / "summary.csv", index=False)
    draw_whole_set(out / "whole_set.png", main_set, steady, cells, placed_cells)
    groups = [group for group in main_set.group.unique() if group not in ("", "other")]
    if groups:
        pd.DataFrame([line for group in groups for line in summarise(main_set[main_set.group == group], group, MEASURES)]).to_csv(out / "exploratory.csv", index=False)
        draw_groups(out / "exploratory.png", main_set, steady, groups)
    if len(placed):
        draw_landscape(out / "mitolandscape.png", placed, distances)
    print(f"{len(kept)} recordings kept, {len(main_set)} in the main set -> {out}")
    print(summary.to_string(index=False))
    return 0


# ---------------------------------------------------------------- measures

def measure_recordings(results, conditions_file):
    """One line per recording, and {recording: distance from the cell body of each of its tracks}."""
    dashboard = pd.read_csv(results / "qc_dashboard.csv", keep_default_na=False)
    if "main_set" not in dashboard:
        sys.exit("[ERROR] no verdicts in qc_dashboard.csv: run aggregate.py with the manual review")
    dashboard = dashboard[(dashboard.excluded == "") & (dashboard.main_set != "") & (dashboard.stage5_done != "")]
    conditions = pd.read_csv(conditions_file, keep_default_na=False, dtype=str).set_index("movie_id")
    unknown = sorted(set(dashboard.movie_id) - set(conditions.index))
    if unknown:
        sys.exit(f"[ERROR] not in {conditions_file}: {unknown}")

    columns = ["movie_id", "TRACK_ID", "FRAME", "POSITION_X", "POSITION_Y", "volume_um3", "branch_length_um", "geodesic_soma_dist_um", "morphology_class"]
    spots_of = dict(list(pd.read_csv(results / "all_spots_profiled.csv", usecols=columns).groupby("movie_id")))
    volume = pd.read_csv(results / "all_process_profiles.csv").groupby("movie_id").mean_mito_volume_um3.sum()
    rows, distances = [], {}
    for r in dashboard.itertuples():
        about, spots = conditions.loc[r.movie_id], spots_of[r.movie_id]
        tracks = spots.assign(dot=spots.morphology_class == "punctus").groupby("TRACK_ID").agg(
            volume=("volume_um3", "median"), length=("branch_length_um", "median"), distance=("geodesic_soma_dist_um", "median"), dot=("dot", "mean"))
        interval, z_step = (float(part[2:]) for part in r.protocol.split("_")[:2])
        moved, moving, step, away = movement(spots, interval)
        rows.append({
            "movie_id": r.movie_id, "number": about["number"],
            **{c: about[c] for c in ("group", "day", "outline", "cell_body", "same_cell", "copy_of")},
            "also_green": "y" if "also green" in about["note"] else "", "main_set": about.get("main_set") or r.main_set,
            "frame_interval_s": interval, "z_step_um": z_step, "frames": r.size_t, "tracks": len(tracks),
            "objects_per_frame": float(r.mean_objects_per_frame), "mito_volume_um3": volume[r.movie_id],
            "volume_um3": tracks.volume.median(), "length_um": tracks.length.median(), "dot_pct": 100 * tracks["dot"].mean(),
            "soma_distance_um": tracks.distance.median(), "moved_um_per_min": moved, "moving_pct": moving, "movement_lag_s": step,
            "in_body_pct": 100 * (tracks.distance <= 0).mean(), "away_pct": away,
            "alignment_jumps": alignment_jumps(Path(r.final_dir) / f"{r.movie_id}_drift_shifts.csv")})
        distances[r.movie_id] = tracks.distance.dropna().to_numpy()
    return pd.DataFrame(rows), distances


def movement(spots, interval_s):
    """(median distance moved, % moving, length of the step in s, % of steps that go away from the cell body)"""
    steps, step_s = steps_of_tracks(spots, interval_s)
    if steps is None:
        return np.nan, np.nan, np.nan, np.nan
    tracks = steps.groupby("track")[["r", "moving"]].mean()
    outside = (steps.d0 > 0) | (steps.d1 > 0)
    change = (steps.d1 - steps.d0)[steps.moving & outside]
    away, toward = (change > ALONG_UM).sum(), (change < -ALONG_UM).sum()
    away_pct = 100 * away / (away + toward) if away + toward >= MIN_STEPS else np.nan
    return tracks.r.median(), 100 * tracks.moving.mean(), step_s, away_pct


def steps_of_tracks(spots, interval_s):
    """
    Every step of every track over about STEP_S: frame t, track, movement x, y and r, whether it is moving, and the distance
    from the cell body before (d0) and after (d1). Also the length of the step in s. (None, nan) if no step is possible.
    """
    frames = max(1, round(STEP_S / interval_s))
    if not STEP_RANGE_S[0] <= frames * interval_s <= STEP_RANGE_S[1]:
        return None, np.nan
    before = spots[["TRACK_ID", "FRAME", "POSITION_X", "POSITION_Y", "geodesic_soma_dist_um"]]
    pairs = before.merge(before.assign(FRAME=before.FRAME - frames), on=["TRACK_ID", "FRAME"], suffixes=("", "_later"))
    if pairs.empty:
        return None, np.nan
    steps = pd.DataFrame({"t": pairs.FRAME, "track": pairs.TRACK_ID, "x": pairs.POSITION_X_later - pairs.POSITION_X,
                          "y": pairs.POSITION_Y_later - pairs.POSITION_Y, "d0": pairs.geodesic_soma_dist_um, "d1": pairs.geodesic_soma_dist_um_later})
    # What all objects of a frame have in common is leftover drift. With fewer than 5 objects that cannot be told
    enough = steps.groupby("t").x.transform("size") >= 5
    for axis in ("x", "y"):
        steps[axis] -= steps.groupby("t")[axis].transform("median").where(enough, 0)
    steps["r"] = np.hypot(steps.x, steps.y)
    steps["moving"] = steps.r > MOVING_UM
    return steps, frames * interval_s


def alignment_jumps(drift_file):
    return int(jump_frames(pd.read_csv(drift_file)[["dz_um", "dy_um", "dx_um"]].to_numpy()).sum())


def one_line_per_cell(recordings):
    names = [name for name, _, _ in MEASURES + CELL_MEASURES + PLACE_MEASURES]
    return recordings[names].groupby(cell_name(recordings)).mean()


def cell_name(recordings):
    return recordings.same_cell.where(recordings.same_cell != "", recordings.movie_id)


def summarise(recordings, name, measures):
    lines = []
    for measure, _, unit in measures:
        values = recordings[measure].dropna()
        numbers = values.quantile([0, .25, .5, .75, 1]).round(3).tolist() if len(values) else [np.nan] * 5
        lines.append({"set": name, "measure": measure, "unit": unit, "recordings": len(values), **dict(zip(("min", "q1", "median", "q3", "max"), numbers))})
    return lines


# ---------------------------------------------------------------- figures

def draw_whole_set(path, main_set, steady, cells, placed_cells):
    panels = []
    for measure, title, unit in MEASURES:
        source = steady if measure in MOVEMENT else main_set
        values = source[measure].dropna().tolist()
        panels.append((title, unit + (f" ({len(values)} recordings with steady alignment)" if measure in MOVEMENT else ""), [("", values, BLUE)]))
    for source, measures in ((cells, CELL_MEASURES), (placed_cells, PLACE_MEASURES)):
        for measure, title, unit in measures:
            values = source[measure].dropna().tolist()
            panels.append((title, f"{unit} ({len(values)} whole cells)", [("", values, BLUE)]))
    dot_chart(path, "Mitochondria in the whole set", f"Each dot is one recording ({len(main_set)} recordings) or, where it says so, one cell. "
              "Black bar: median.", panels, 2, (760, 270))


def draw_groups(path, main_set, steady, groups):
    panels = []
    for measure, title, unit in MEASURES:
        if measure not in ("volume_um3", "length_um", "moved_um_per_min"):
            continue
        source = steady if measure in MOVEMENT else main_set
        rows = [(group, source.loc[source.group == group, measure].dropna().tolist(), BLUE if i % 2 else ORANGE) for i, group in enumerate(groups)]
        panels.append((title, unit + (" (recordings with steady alignment)" if measure in MOVEMENT else ""), rows))
    dot_chart(path, "Exploratory: groups", "Each dot is one recording. Black bar: median. Too few recordings to draw conclusions.", panels, 1, (1050, 360))


def draw_landscape(path, placed, distances):
    """One row per cell, from the shortest to the longest; bars = share of its mitochondria at each distance from the cell body."""
    cells = [("no. " + ", ".join(rows.number.astype(str)), np.concatenate([distances[m] for m in rows.movie_id]))
             for _, rows in placed.groupby(cell_name(placed))]
    cells.sort(key=lambda cell: cell[1].max())
    left, right, top, row_height = 330, 1500, 190, 62
    marks = ticks(max(d.max() for _, d in cells))
    scale, base = (right - left) / marks[-1], top + row_height * len(cells)

    image = Image.new("RGB", (1560, base + 60), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((40, 24), "Where mitochondria sit along the cell", font=font(34, True), fill=INK)
    draw.text((40, 70), f"{len(cells)} cells. Bars: share of the cell's mitochondria in each {LANDSCAPE_STEP_UM:g} µm outside the cell body; "
              "grey line: to the farthest one.", font=font(20), fill=MUTED)
    draw.text((40, top - 46), "In the cell body", font=font(19, True), fill=INK)
    draw.text((left, top - 46), "Distance from the cell body (µm)", font=font(19, True), fill=INK)
    for v in marks:
        draw.line((left + v * scale, top - 12, left + v * scale, base), fill=GRID, width=2)
        draw.text((left + v * scale, base + 8), f"{v:g}", font=font(18), fill=MUTED, anchor="ma")

    edges = np.arange(0, marks[-1] + LANDSCAPE_STEP_UM, LANDSCAPE_STEP_UM)
    shares = [np.histogram(d[d > 0], edges)[0] / len(d) for _, d in cells]
    tallest = max(share.max() for share in shares)
    for i, ((name, d), share) in enumerate(zip(cells, shares)):
        y = top + row_height * (i + 1) - 8
        draw.text((40, y - 22), f"{100 * (d <= 0).mean():.0f}%", font=font(20, True), fill=INK)
        draw.text((120, y - 21), name, font=font(17), fill=MUTED)
        draw.line((left, y, left + d.max() * scale, y), fill="#b4b4b4", width=2)
        for k in np.flatnonzero(share):
            x = left + k * LANDSCAPE_STEP_UM * scale
            draw.rectangle((x + 1, y - max(2, share[k] / tallest * (row_height - 16)), x + LANDSCAPE_STEP_UM * scale - 1, y), fill=BLUE)
    image.save(path)


if __name__ == "__main__":
    sys.exit(main())
