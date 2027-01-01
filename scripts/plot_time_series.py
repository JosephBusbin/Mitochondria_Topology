#!/usr/bin/env python3
"""
One recording over time, as one figure.

  top left    the cell at a few times, seen from above
  top right   the brightest mitochondria at each distance from the cell body, over time (dark = bright). It comes straight
              from the image, without segmentation or tracking. Tracks that moved far are drawn on top
  bottom      per frame: number and length of the mitochondria, movement per minute, and brightness of the original image.
              Fading alone can change the first three, so compare them with the last

Number and length count every object, not only tracked ones: tracks need several frames, so they are always fewer at both ends.
"Change" compares the first third of the recording with the last third.

Writes to --out-dir: time_series_<number>.png and time_series_<number>.csv (one line per frame)

  python scripts/plot_time_series.py --results RUN/results --work-root WORK --number 47 --out-dir DIR
"""

# ------------------------------------------------------------------ settings you can tune
MOVED_FAR_UM = 3.0          # draw a track if it ends this much closer to, or farther from, the cell body
MIN_TRACK_SPOTS = 4         # leave out shorter tracks
DISTANCE_STEP_UM = 0.5      # height of one line in the picture at the top right
FILM_PICTURES = 4           # number of pictures at the top left, unless --film gives the times
# ---------------------------------------------------------------------------------------

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image, ImageDraw

import stage5b_profile
from describe_run import steps_of_tracks
from drawing import BLUE, GRID, INK, MUTED, ORANGE, WHITE, font, ticks
from tiff_io import read_tiff

S = 2                       # drawn twice as large and then reduced, for smooth lines
SIZE = (1640, 1060)
PANELS = [("number", "Number", "mitochondria per frame"), ("length_um", "Length", "µm, median"),
          ("moved_um_per_min", "Movement", "µm in one minute, median"), ("brightness_pct", "Image brightness", "% of the start (check)")]


def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, type=Path, help="the run's results folder")
    parser.add_argument("--work-root", required=True, type=Path, help="the run's work folder, with <folder>/<movie>/")
    parser.add_argument("--number", required=True, help="the recording's number in config/movie_conditions.csv")
    parser.add_argument("--conditions", type=Path, default=repo / "config/movie_conditions.csv")
    parser.add_argument("--minutes", type=float, default=float("inf"), help="use only the start, for example if the alignment fails later")
    parser.add_argument("--film", default="", help="times of the pictures in minutes, for example 0,2,4,6")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    numbers = pd.read_csv(args.conditions, dtype=str).set_index("number").movie_id
    if args.number not in numbers:
        sys.exit(f"[ERROR] {args.conditions} has no recording number {args.number}")
    movie = numbers[args.number]
    row = pd.read_csv(args.results / "qc_dashboard.csv", dtype=str, keep_default_na=False).set_index("movie_id").loc[movie]
    file = lambda ending: args.work_root / row["cohort"] / movie / f"{movie}_{ending}"
    size = json.loads(file("provenance.json").read_text())["calibration"]
    dt, voxel_um = float(size["dt_s"]), (size["dz_um"], size["dy_um"], size["dx_um"])
    cell = read_tiff(file("cell_mask.tif"), axes="ZYX")[0] > 0
    labels, image = (read_tiff(file(name), axes="TZYX")[0] for name in ("mito_labels.tif", "mito_norm.tif"))
    frames = int(min(len(labels), args.minutes * 60 // dt + 1))
    labels, image = labels[:frames], image[:frames]
    tracks = pd.read_csv(file("snt_mitolandscape_tracks.csv"))
    tracks = tracks[tracks.FRAME < frames]

    _, compartment, distance = stage5b_profile.divide_cell(cell, stage5b_profile.bridge_gaps(cell, voxel_um)[0], voxel_um)
    objects = stage5b_profile.measure_objects(labels, voxel_um, cell, compartment, distance, stage5b_profile.BODY_MARGIN_UM)
    light = brightness(row["movie_path"], int(row["channel_mito"] or 1), frames)
    table, step_s = per_frame(objects, tracks, light, dt)
    table.round(4).to_csv(args.out_dir / f"time_series_{args.number}.csv", index_label="frame")

    minutes = float(table.minutes.iloc[-1])
    film = [float(v) for v in args.film.split(",")] if args.film else np.linspace(0, minutes, FILM_PICTURES).tolist()
    picture = Image.new("RGB", (SIZE[0] * S, SIZE[1] * S), WHITE)
    draw = ImageDraw.Draw(picture)
    draw.text((40 * S, 22 * S), f"Mitochondria in one cell over {minutes:.0f} minutes", font=font(32 * S, True), fill=INK)
    draw.text((40 * S, 66 * S), f"Recording no. {args.number}: {frames} frames, one every {dt:.0f} s.", font=font(19 * S), fill=MUTED)
    print(f"no. {args.number}: {movie}\n{frames} frames, {minutes:.1f} min")
    x = draw_film(picture, draw, image, film, dt)
    draw_distances(picture, draw, (x + 20, 116, 1600, 670), image, cell, distance, tracks, minutes, dt)
    for i, panel in enumerate(PANELS):
        draw_panel(draw, (40 + i * 400, 710, 400 + i * 400, 1030), table, *panel, minutes, step_s)
    picture.resize(SIZE, Image.LANCZOS).save(args.out_dir / f"time_series_{args.number}.png")
    return 0


# ---------------------------------------------------------------- numbers

def per_frame(objects, tracks, light, dt):
    """The table, and the length of the steps over which movement is measured."""
    rows = pd.DataFrame([{"t": t, "length": o["branch_length_um"], "volume": o["volume_um3"]} for (t, _), o in objects.items()])
    table = rows.groupby("t").agg(number=("length", "size"), length_um=("length", "median"), volume_um3=("volume", "median")).reindex(range(len(light)))
    steps, step_s = steps_of_tracks(tracks, dt)
    table["moved_um_per_min"] = np.nan if steps is None else steps.groupby("t").r.median()
    table["brightness"] = light
    table["brightness_pct"] = 100 * table.brightness / table.brightness.iloc[:max(1, len(light) // 10)].median()
    table.insert(0, "minutes", np.arange(len(light)) * dt / 60)
    return table, step_s


def brightness(path, channel, frames):
    """Of the original image, for every frame: brightest 0.1% above the median, seen from above."""
    values = []
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        length = dict(zip(series.axes, series.shape))
        order = [axis for axis in series.axes if axis not in "YX"]
        pages = np.arange(len(series.pages)).reshape([length[axis] for axis in order])
        for t in range(frames):
            wanted = pages[tuple({"T": t, "C": channel - 1}.get(axis, slice(None)) for axis in order)]
            flat = np.max([series.pages[int(i)].asarray() for i in wanted.ravel()], axis=0)
            values.append(float(np.percentile(flat, 99.9) - np.median(flat)))
    return np.array(values)


def brightest_at_distance(image, cell, distance):
    """(distance steps, frames): the brightest voxel at each distance from the cell body."""
    outside_body = cell & (distance > 0)
    steps = int(np.ceil(float(distance.max()) / DISTANCE_STEP_UM))
    step_of = np.minimum((distance[outside_body] / DISTANCE_STEP_UM).astype(int), steps - 1)
    result = np.zeros((steps, len(image)), np.float32)
    for t, frame in enumerate(image):
        column = np.zeros(steps, image.dtype)
        np.maximum.at(column, step_of, frame[outside_body])
        result[:, t] = column
    return result


# ---------------------------------------------------------------- drawing

def draw_film(picture, draw, image, times, dt):
    """Pictures of the cell, turned upright. Returns where they end."""
    white = float(np.percentile(image[0][image[0] > 0], 99.5))
    x, y, width, height = 40, 150, 175, 486
    for minute in times:
        flat = image[min(len(image) - 1, round(minute * 60 / dt))].max(axis=0).astype(np.float32)
        flat = np.rot90(flat) if flat.shape[1] > flat.shape[0] else flat
        tile = Image.fromarray((np.clip(flat / white, 0, 1) ** 0.6 * 255).astype(np.uint8))
        scale = min(width * S / tile.width, height * S / tile.height)
        tile = tile.resize((int(tile.width * scale), int(tile.height * scale)), Image.LANCZOS)
        picture.paste("#000000", (x * S, y * S, (x + width) * S, (y + height) * S))
        picture.paste(tile, (x * S + (width * S - tile.width) // 2, y * S + (height * S - tile.height) // 2))
        draw.text((x * S, 120 * S), f"{minute:.0f} min", font=font(19 * S, True), fill=INK)
        x += width + 8
    return x


def draw_distances(picture, draw, box, image, cell, distance, tracks, minutes, dt):
    light = brightest_at_distance(image, cell, distance)
    reach = len(light) * DISTANCE_STEP_UM
    fx, fy = draw_axes(draw, box, "Distance from the cell body", "µm; dark bands = mitochondria", minutes, reach, "minutes", exact=True)
    grey = 255 - (np.clip(light / max(np.percentile(light, 99), 1), 0, 1) ** 0.7 * 235).astype(np.uint8)
    left, top, right, bottom = int(fx(0)), int(fy(reach)), int(fx(minutes)), int(fy(0))
    picture.paste(Image.fromarray(grey[::-1]).resize((right - left, bottom - top), Image.BILINEAR).convert("RGB"), (left, top))

    lines = [track.sort_values("FRAME") for _, track in tracks.dropna(subset=["geodesic_soma_dist_um"]).groupby("TRACK_ID")]
    lines = [(track.geodesic_soma_dist_um.iloc[-1] - track.geodesic_soma_dist_um.iloc[0], track) for track in lines if len(track) >= MIN_TRACK_SPOTS]
    groups = [("moved away", BLUE, [track for net, track in lines if net >= MOVED_FAR_UM]),
              ("moved toward it", ORANGE, [track for net, track in lines if net <= -MOVED_FAR_UM])]
    print(f"{len(lines)} tracks, " + ", ".join(f"{name} {len(members)}" for name, _, members in groups))
    for _, colour, members in groups:
        for track in members:
            draw.line([(fx(t * dt / 60), fy(d)) for t, d in zip(track.FRAME, track.geodesic_soma_dist_um)], fill=colour, width=3 * S // 2, joint="curve")
    x, y = 1600, 130 * S
    for name, colour, members in reversed(groups):
        text = f"{name} ({len(members)})"
        x -= int(draw.textlength(text, font=font(17 * S)) / S)
        draw.text((x * S, y), text, font=font(17 * S), fill=INK, anchor="lm")
        draw.line(((x - 36) * S, y, (x - 8) * S, y), fill=colour, width=4 * S)
        x -= 60


def draw_panel(draw, box, table, column, title, unit, minutes, step_s):
    """Every frame a dot, a running median as the line, and the change from the first to the last third."""
    values = table[column].dropna()
    if values.empty:
        draw_axes(draw, box, title, "not measurable at this frame interval", minutes, 1, "minutes")
        return
    third = max(1, len(values) // 3)
    first, last = np.median(values.iloc[:third]), np.median(values.iloc[-third:])
    check = column == "brightness_pct"
    fx, fy = draw_axes(draw, box, title, unit, minutes, values.max(), "minutes")
    times = table.minutes[values.index] + (step_s / 120 if column == "moved_um_per_min" else 0)     # the middle of each step
    for t, v in zip(times, values):
        draw.ellipse((fx(t) - 2 * S, fy(v) - 2 * S, fx(t) + 2 * S, fy(v) + 2 * S), fill="#d0d0d0" if check else "#b9d5f5")
    smooth = values.rolling(max(3, len(values) // 12), center=True, min_periods=1).median()
    draw.line([(fx(t), fy(v)) for t, v in zip(times, smooth)], fill=MUTED if check else BLUE, width=2 * S)
    draw.text((box[2] * S, (box[1] + 4) * S), f"change {100 * (last / first - 1):+.0f}%", font=font(17 * S), fill=INK, anchor="ra")
    print(f"  {title}: first third {first:.3f}, last third {last:.3f} ({100 * (last / first - 1):+.1f}%); "
          f"rank correlation with brightness {values.corr(table.brightness_pct[values.index], 'spearman'):+.2f}")


def draw_axes(draw, box, title, unit, x_max, y_max, x_label, exact=False):
    """Returns two functions that turn values into pixels. exact: the axis ends at y_max, not at the next round number."""
    x0, y0, x1, y1 = (v * S for v in box)
    draw.text((x0, y0), title, font=font(22 * S, True), fill=INK)
    draw.text((x0, y0 + 30 * S), unit, font=font(17 * S), fill=MUTED)
    left, top, right, bottom = x0 + 62 * S, y0 + 68 * S, x1, y1 - 34 * S
    y_marks, x_marks = ticks(y_max), ticks(x_max)
    highest = y_max if exact else y_marks[-1]
    fx = lambda v: left + v / x_max * (right - left)
    fy = lambda v: bottom - v / highest * (bottom - top)
    for v in y_marks[y_marks <= highest * 1.001]:
        draw.line((left, fy(v), right, fy(v)), fill=GRID, width=S)
        draw.text((left - 8 * S, fy(v)), f"{v:,.4g}", font=font(15 * S), fill=MUTED, anchor="rm")
    for v in x_marks[x_marks <= x_max * 1.001]:
        draw.text((fx(v), bottom + 7 * S), f"{v:g}", font=font(15 * S), fill=MUTED, anchor="ma")
    draw.text((right, bottom + 24 * S), x_label, font=font(15 * S), fill=MUTED, anchor="ra")
    return fx, fy


if __name__ == "__main__":
    sys.exit(main())
