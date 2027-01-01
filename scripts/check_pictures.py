#!/usr/bin/env python3
"""
Pictures for checking a finished run by eye, and the form for your verdicts.

For every recording:
  segmentation/   first and last frame, brightest slice: the image | an earlier run's outlines in red (if given) |
                  this run's outlines in cyan | ilastik's probability, with a white line at the threshold
  tracks/         four times, seen from above. The same mitochondrion should keep its colour. White = not in a track
For the run:
  START_HERE.md      all pictures on one page
  visual_check.csv   one line per recording to fill in. Save it as RUN/manual_review.csv for aggregate.py.
                     An existing form is never overwritten

  python scripts/check_pictures.py --run-dir RUN --work-root WORK --out-dir DIR
         [--compare-work OLD_WORK --compare-dashboard OLD_RUN/results/qc_dashboard.csv] [--movies PART_OF_NAME ...]
"""

# ------------------------------------------------------------------ settings you can tune
SLICE_WIDTH_PX = 470        # width of a segmentation picture
TRACKS_WIDTH_PX = 700       # width of a tracks picture
BRIGHTEN = 0.6              # for tracks: below 1 makes dim mitochondria easier to see, 1 = as it is
MANY_MORE = 2               # list a recording first if it has more than this many times the objects of the earlier run
# ---------------------------------------------------------------------------------------

import argparse
import csv
import json
import re
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
import tifffile
from skimage.segmentation import find_boundaries

CYAN, RED, WHITE = (255, 255, 60), (60, 60, 255), (255, 255, 255)
GAP = 6
FORM = ["segmentation (good/too many/too few)", "tracks (good/bad)", "keep (y/n)", "notes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, type=Path, help="run folder with results/qc_dashboard.csv")
    parser.add_argument("--work-root", required=True, type=Path, help="the run's work folder")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--compare-work", type=Path, help="work folder of an earlier run")
    parser.add_argument("--compare-dashboard", type=Path, help="qc_dashboard.csv of the earlier run")
    parser.add_argument("--movies", nargs="*", help="only recordings whose name contains one of these")
    parser.add_argument("--conditions", type=Path, default=Path(__file__).resolve().parents[1] / "config/movie_conditions.csv", help="for the numbers")
    args = parser.parse_args()

    dashboard = read_table(args.run_dir / "results" / "qc_dashboard.csv")
    if not dashboard:
        sys.exit(f"[ERROR] no {args.run_dir}/results/qc_dashboard.csv: run aggregate.py first")
    earlier = {r["movie_id"]: r for r in read_table(args.compare_dashboard)} if args.compare_dashboard else {}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    drawn, failed = [], 0
    for row in dashboard:
        movie = row["movie_id"]
        if row.get("excluded") or (args.movies and not any(part in movie for part in args.movies)):
            continue
        folder = Path(row["cohort"]) / movie
        if not (args.work_root / folder / f"{movie}_stage5.done").exists():
            print(f"[SKIP] {movie}: Stage 5 is not complete")
            continue
        try:
            old_labels = args.compare_work / folder / f"{movie}_mito_labels.tif" if args.compare_work else None
            draw_segmentation(args.work_root / folder, movie, old_labels, args.out_dir / "segmentation" / file_name(movie))
            draw_tracks(args.work_root / folder, movie, args.out_dir / "tracks" / file_name(movie))
            drawn.append(row)
            print(f"[OK] {movie}", flush=True)
        except Exception:                                   # one broken recording must not stop the others
            failed += 1
            print(f"[ERROR] {movie}")
            traceback.print_exc()
    write_page(args.out_dir, args.run_dir.name, drawn, earlier, {r["movie_id"]: r["number"] for r in read_table(args.conditions)}, earlier_drawn=bool(args.compare_work))
    print(f"{len(drawn)} recordings drawn, {failed} failed -> {args.out_dir}")
    return 1 if failed else 0


def draw_segmentation(folder, movie, old_labels, out):
    file = lambda ending: folder / f"{movie}_{ending}"
    settings = json.loads(file("provenance.json").read_text()).get("settings", {})
    threshold = settings.get("stage4_segment", {}).get("FOREGROUND_PROBABILITY", 0.5)
    cell = tifffile.imread(file("cell_mask.tif")) > 0
    rows = []
    for t in (0, number_of_frames(file) - 1):
        image, labels, probability = (read_frame(file(name), t) for name in ("mito_norm.tif", "mito_labels.tif", "Probabilities.tif"))
        z = int(image.sum(axis=(1, 2), dtype=float).argmax())   # chosen from the image, not from what was found in it
        layers = [image[z], labels[z], probability[z], cell[z]]
        if old_labels and old_labels.exists() and (old := read_frame(old_labels, t)).shape == labels.shape:
            layers.append(old[z])
        layers = upright([layer[around((image[z] > 0) | cell[z])] for layer in layers])
        image, labels, probability, cell_slice, *old = layers
        size = (SLICE_WIDTH_PX, max(1, round(image.shape[0] * SLICE_WIDTH_PX / image.shape[1])))
        plain = cv2.cvtColor(enlarge(grey(image), size), cv2.COLOR_GRAY2BGR)
        share = lambda found: 100 * (found & cell_slice).sum() / max(1, cell_slice.sum())

        tiles = [with_title(plain, f"frame {t}, slice {z}: the image", "nothing drawn on it")]
        for name, found, colour in [("earlier run", o, RED) for o in old] + [("this run", labels, CYAN)]:
            outlined = plain.copy()
            outlined[find_boundaries(enlarge(found.astype(np.int32), size), mode="inner")] = colour
            tiles.append(with_title(outlined, f"{name}: {len(np.unique(found[found > 0]))} objects in this slice", f"{share(found > 0):.1f}% of the cell in this slice"))
        heat = cv2.applyColorMap((np.clip(enlarge(probability, size), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
        heat[find_boundaries(enlarge((probability > threshold).astype(np.uint8), size), mode="inner")] = WHITE
        heat = np.hstack([heat, colour_scale(size[1])])
        tiles.append(with_title(heat, "probability of mitochondria", f"white line: {threshold}; {share(probability > threshold):.1f}% of the cell is above it"))
        rows.append(tiles)
    save_sheet(out, movie, rows)


def draw_tracks(folder, movie, out):
    file = lambda ending: folder / f"{movie}_{ending}"
    dt = json.loads(file("provenance.json").read_text())["calibration"]["dt_s"]
    track_of = {(int(s["FRAME"]), int(s["label_id"])): int(s["TRACK_ID"]) for s in read_table(file("spots.csv"))}
    box = around((tifffile.imread(file("cell_mask.tif")) > 0).any(axis=0))
    last = number_of_frames(file) - 1
    tiles = []
    for t in sorted({0, last // 3, 2 * last // 3, last}):
        image, labels = (read_frame(file(name), t)[(slice(None), *box)] for name in ("mito_norm.tif", "mito_labels.tif"))
        flat, seen = upright([image.max(axis=0), labels_from_above(image, labels)])
        size = (TRACKS_WIDTH_PX, max(1, round(flat.shape[0] * TRACKS_WIDTH_PX / flat.shape[1])))
        picture = cv2.cvtColor(enlarge(grey(flat, BRIGHTEN), size), cv2.COLOR_GRAY2BGR)
        large = enlarge(seen, size)
        edge = find_boundaries(large, mode="inner")
        objects = [int(n) for n in np.unique(seen[seen > 0])]
        for n in objects:
            picture[edge & (large == n)] = track_colour(track_of[t, n]) if (t, n) in track_of else WHITE
        without = sum((t, n) not in track_of for n in objects)
        tiles.append(with_title(picture, f"frame {t} ({t * dt:.0f} s): {len(objects)} objects seen from above", f"one colour per track; white = not in a track ({without})"))
    save_sheet(out, movie, [tiles[:2], tiles[2:]] if len(tiles) > 2 else [tiles])


def write_page(folder, run, rows, earlier, numbers, earlier_drawn=False):
    """New recordings first, then those that changed most against the earlier run. numbers: known ones, used if every recording has one. earlier_drawn: the pictures show its outlines"""
    known_numbers = all(row["movie_id"] in numbers for row in rows)
    number = lambda row, key: float(row.get(key) or "nan")
    show = lambda value: "-" if value != value else f"{value:.0f}"

    def times_more(row):
        before = number(earlier.get(row["movie_id"], {}), "mean_objects_per_frame")
        ratio = number(row, "mean_objects_per_frame") / before if before > 0 else 0
        return ratio if ratio == ratio else 0

    new = [r for r in rows if earlier and r["movie_id"] not in earlier]
    known = sorted((r for r in rows if r not in new), key=times_more, reverse=True)
    groups = [("New recordings", new), (f"More than {MANY_MORE} times as many objects as in the earlier run", [r for r in known if times_more(r) > MANY_MORE]),
              ("All others", [r for r in known if times_more(r) <= MANY_MORE])]
    lines = [f"# Check of {run} by eye", "", f"{len(rows)} recordings. Write your verdicts into `visual_check.csv`, which has the same order.", "",
             f"- **Segmentation:** cyan = this run{', red = the earlier one' if earlier_drawn else ''}. With method S0 the pipeline keeps what lies inside the white line of the probability picture; with S2 this is only one of four votes on the outline.",
             "- **Tracks:** four times, seen from above. The same mitochondrion should keep its colour.", ""]
    form = []
    for title, members in groups:
        if members:
            lines += [f"## {title} ({len(members)})", ""]
        for row in members:
            before, movie = earlier.get(row["movie_id"], {}), row["movie_id"]
            form.append({"number": numbers[movie] if known_numbers else len(form) + 1, "movie_id": movie, **dict.fromkeys(FORM, "")})
            lines += [f"### No. {form[-1]['number']}: {movie}", "",
                      f"{row['cohort']} | contrast {show(number(row, 'raw_mito_contrast_sigma'))} | objects per frame {show(number(row, 'mean_objects_per_frame'))} "
                      f"(earlier: {show(number(before, 'mean_objects_per_frame'))}) | tracks {show(number(row, 'total_tracks'))} "
                      f"(earlier: {show(number(before, 'total_tracks'))}) | edge of the image: {row.get('edge_flag') or 'ok'}", "",
                      *(line for kind in ("segmentation", "tracks") for line in (f"![{kind}]({kind}/{file_name(movie)})", ""))]
    (folder / "START_HERE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if form and not (folder / "visual_check.csv").exists():
        with open(folder / "visual_check.csv", "w", newline="", encoding="utf-8") as f:
            table = csv.DictWriter(f, list(form[0]))
            table.writeheader()
            table.writerows(form)


# ---------------------------------------------------------------- small helpers

def number_of_frames(file):
    return len(read_table(file("drift_shifts.csv")))


def read_frame(path, t):
    """One frame (Z, Y, X) without loading the whole file."""
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        slices = dict(zip(series.axes, series.shape)).get("Z", 1)
        return np.stack([series.pages[i].asarray() for i in range(t * slices, (t + 1) * slices)])


def labels_from_above(image, labels):
    """For every pixel the label of the brightest labelled voxel below it."""
    best = np.where(labels > 0, image.astype(np.int64) + 1, 0).argmax(axis=0)
    return np.take_along_axis(labels, best[None], axis=0)[0].astype(np.int64)


def around(mask, margin=4):
    rows, columns = np.nonzero(mask)
    if not rows.size:
        return slice(None), slice(None)
    return tuple(slice(max(0, v.min() - margin), v.max() + margin + 1) for v in (rows, columns))


def upright(layers):
    """Turn tall pictures on their side: they use the page better."""
    return [np.ascontiguousarray(a.T) for a in layers] if layers[0].shape[0] > 1.3 * layers[0].shape[1] else layers


def grey(image, gamma=1.0):
    bright = np.percentile(image[image > 0], 99.5) if image.any() else 1
    return (np.clip(image / max(float(bright), 1), 0, 1) ** gamma * 255).astype(np.uint8)


def enlarge(image, size):
    """Without mixing neighbouring pixels, so that labels stay whole numbers."""
    rows = (np.arange(size[1]) * image.shape[0] / size[1]).astype(int)
    columns = (np.arange(size[0]) * image.shape[1] / size[0]).astype(int)
    return image[rows][:, columns]


def track_colour(track):
    hue = int(track * 137.508 % 180)                        # the golden angle keeps neighbouring numbers apart
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[[hue, 190, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


def colour_scale(height):
    scale = np.zeros((height, 56, 3), np.uint8)
    scale[:, 4:20] = cv2.applyColorMap(np.linspace(255, 0, height).astype(np.uint8)[:, None].repeat(16, 1), cv2.COLORMAP_MAGMA)
    for text, y in (("1.0", 11), ("0.5", height // 2 + 4), ("0.0", height - 3)):
        write(scale, text, (26, y), 0.38)
    return scale


def with_title(picture, first, second):
    head = np.full((40, picture.shape[1], 3), 32, np.uint8)
    write(head, first, (5, 16), 0.45)
    write(head, second, (5, 33), 0.38)
    return np.vstack([head, picture])


def write(picture, text, place, size):
    cv2.putText(picture, text, place, cv2.FONT_HERSHEY_SIMPLEX, size, (230, 230, 230), 1, cv2.LINE_AA)


def save_sheet(path, title, rows):
    width = max(sum(tile.shape[1] + GAP for tile in row) + GAP for row in rows)
    sheet = np.zeros((30 + sum(max(tile.shape[0] for tile in row) + GAP for row in rows), width, 3), np.uint8)
    write(sheet, title[:max(20, width // 9)], (GAP, 20), 0.5)
    y = 30
    for row in rows:
        x = GAP
        for tile in row:
            sheet[y + GAP:y + GAP + tile.shape[0], x:x + tile.shape[1]] = tile
            x += tile.shape[1] + GAP
        y += max(tile.shape[0] for tile in row) + GAP
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), sheet):
        raise OSError(f"cannot write {path}")


def file_name(movie):
    """Spaces and brackets would break the links on the page."""
    return re.sub(r"[^A-Za-z0-9._+-]+", "_", movie) + ".png"


def read_table(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    sys.exit(main())
