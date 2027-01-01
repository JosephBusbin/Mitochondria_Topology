#!/usr/bin/env python3
"""
The four pictures of the README.

  drawn        tda_landscape.png      brightness as a landscape with peaks, from made-up data
               baseline_and_tda.png   S0 and S2 side by side, from the numbers below
  recording    pipeline_graphic.png   one frame of a recording after every step
               example_tracking.gif   a small part of it over time, plain and with the tracked mitochondria

  python scripts/readme_graphics.py drawn --out-dir docs/images
  python scripts/readme_graphics.py recording --movie MOVIE.ome.tif --folder WORK_FOLDER --out-dir DIR --loop-at FRAME SLICE ROW COLUMN [--frame N]
      (as a Slurm job, about 8 GB)

Outlines are drawn on the original image, not on the cleaned one, in which noise looks brighter than it is.

WORK_FOLDER holds what Stages 3 to 5 wrote for the recording. Its pictures show lab images: ask before you show them to others.
"""

# ------------------------------------------------------------------ settings you can tune
LOOP_FRAMES = 18            # length of the loop
LOOP_UM = 12                # width of the part it shows
LOOP_MS = 250               # time for each frame
LOOP_SMOOTH_PX = 1.0        # the loop's pictures are smoothed by this much, only for showing. 0 = not
LOOP_SLICES_UM = 2          # and are the mean of the slices up to this far above and below the middle one
TRAIL_FRAMES = 12           # the line behind a mitochondrion shows where it was in this many frames
LARGEST_BYTES = 950_000     # the loop is made shorter until it fits
# From RESULTS.md: (heading, what it means, S0, S2, end of the scale, how to write the numbers)
COMPARED = [("Right mitochondria found", "made-up recordings, score from 0 to 1", 0.52, 0.72, 1, "{:.2f}"),
            ("The same in dim recordings", "made-up recordings, score from 0 to 1", 0.29, 0.55, 1, "{:.2f}"),
            ("Outlines on real recordings", "how bright the area is that only this method marks,\nas % of the area both mark", 66, 30, 100, "{:.0f}%")]
# ---------------------------------------------------------------------------------------

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.segmentation import find_boundaries

from check_pictures import enlarge, grey, labels_from_above, track_colour, upright
from drawing import BLUE, INK, MUTED, ORANGE, WHITE, font

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tda"))
S = 2                       # drawn twice as large and then reduced, for smooth lines
NOISE = "#9a9a9a"
NEAR, FAR = np.array((255, 214, 120)), np.array((37, 90, 224))      # colours for the distance from the cell body


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("drawn", "recording"))
    parser.add_argument("--movie", type=Path)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--frame", type=int, help="frame of pipeline_graphic.png, from 0 (default: the calmest one)")
    parser.add_argument("--loop-at", type=int, nargs=4, metavar=("FRAME", "SLICE", "ROW", "COLUMN"),
                        help="first frame, middle slice and upper left corner of the loop, in pixels from 0")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.what == "drawn":
        draw_landscape(args.out_dir / "tda_landscape.png")
        draw_comparison(args.out_dir / "baseline_and_tda.png")
    elif args.movie and args.folder and args.loop_at:
        example = Example(args.movie, args.folder)
        draw_steps(example, args.out_dir / "pipeline_graphic.png", args.frame)
        draw_loop(example, args.out_dir / "example_tracking.gif", args.loop_at)
    else:
        parser.error("recording needs --movie, --folder and --loop-at")


# ---------------------------------------------------------------- drawn

def landscape():
    """Brightness along a line: three mitochondria, two of them touching, and noise."""
    x = np.linspace(0, 1, 700)
    light = sum(h * np.exp(-((x - m) / w) ** 2) for h, m, w in ((60, 0.20, 0.045), (92, 0.52, 0.050), (68, 0.645, 0.042)))
    bumps = np.random.default_rng(4).normal(0, 1, 700)
    bumps = np.convolve(bumps, np.hanning(26) / np.hanning(26).sum(), "same")
    return x, light + 14 + 5 * bumps / bumps.std() * 0.55


def peaks_of(light):
    """[(place, top, saddle)], the one that stands out most first."""
    from merge_tree import find_peaks
    found = find_peaks(light[None, None], np.ones((1, 1, len(light)), bool))
    saddle = np.where(np.isfinite(found.saddle), found.saddle, light.min())
    return sorted(zip(found.place[:, 2], found.top, saddle), key=lambda p: p[2] - p[1])


def draw_landscape(path):
    x, light = landscape()
    peaks = peaks_of(light)
    real, noise = peaks[:3], peaks[3:]
    limit = 1.8 * max(top - saddle for _, top, saddle in noise)
    image = Image.new("RGB", (1500 * S, 620 * S), WHITE)
    draw = ImageDraw.Draw(image)
    text = lambda at, words, size, bold=False, fill=INK, anchor="la": draw.text((at[0] * S, at[1] * S), words, font=font(size * S, bold), fill=fill, anchor=anchor)
    text((40, 24), "Topology in one picture: which peaks are real?", 32, True)

    left, right, top, bottom = 40, 880, 150, 540
    text((left, 84), "1. See brightness as a landscape", 23, True)
    text((left, 114), "Each peak could be a mitochondrion. The water level sinks from the top.", 18, fill=MUTED)
    px, py = (lambda v: (left + v * (right - left)) * S), (lambda v: (bottom - v / 115 * (bottom - top)) * S)
    draw.polygon([(px(0), py(0)), *((px(a), py(b)) for a, b in zip(x, light)), (px(1), py(0))], fill="#dfe8f5")
    level = 47
    for a in np.arange(0, 1, 0.02):
        draw.line((px(a), py(level), px(a + 0.011), py(level)), fill="#5b8fd6", width=2 * S)
    text((left + 4, py(level) / S - 24), "water level", 17, fill="#3f73ba")
    draw.line([(px(a), py(b)) for a, b in zip(x, light)], fill=INK, width=3 * S, joint="curve")
    for group, colour in ((noise, NOISE), (real, BLUE)):
        for place, high, low in group:
            at, w = px(x[place]), (5 if group is real else 3) * S
            draw.line((at, py(high), at, py(low)), fill=colour, width=w)
            r = (8 if group is real else 4) * S
            draw.ellipse((at - r, py(high) - r, at + r, py(high) + r), fill=colour)
    for name, (place, high, _) in zip("ABC", sorted(real)):
        text((px(x[place]) / S, py(high) / S - 34), name, 23, True, BLUE, "ma")
    text((left, bottom + 12), "position along a line through the image", 17, fill=MUTED)

    left, right = 960, 1450
    text((left, 84), "2. Measure how far each stands out", 23, True)
    text((left, 114), "Bar: from the peak down to where it joins a higher one.", 18, fill=MUTED)
    widest = max(high - low for _, high, low in peaks)
    names = {place: name for name, (place, _, _) in zip("ABC", sorted(real))}
    shown = real + noise[:7]
    for i, (place, high, low) in enumerate(shown):
        y, colour = top + 18 + i * 37, BLUE if i < 3 else NOISE
        length = max((high - low) / widest * (right - left - 40), 3)
        draw.rounded_rectangle(((left + 34) * S, (y - 10) * S, (left + 34 + length) * S, (y + 10) * S), 4 * S, fill=colour)
        text((left + 8, y), names.get(place, ""), 21, True, BLUE, "lm")
    at = left + 34 + limit / widest * (right - left - 40)
    draw.line((at * S, (top - 4) * S, at * S, bottom * S), fill=ORANGE, width=3 * S)
    text((at + 12, bottom - 128), "limit, set by the noise", 18, True, "#c2521a")
    text((at + 12, bottom - 100), "longer bars: mitochondria", 18)
    text((at + 12, bottom - 75), "shorter bars: noise, left out", 18, fill=MUTED)
    text((40, 588), "Made-up data. How far a peak stands out, the length of its bar, is what topology calls its persistence.", 17, fill=MUTED)
    save(image, path)


def draw_comparison(path):
    image = Image.new("RGB", (1500 * S, 420 * S), WHITE)
    draw = ImageDraw.Draw(image)
    text = lambda at, words, size, bold=False, fill=INK, anchor="la": draw.text((at[0] * S, at[1] * S), words, font=font(size * S, bold), fill=fill, anchor=anchor)
    text((40, 24), "The baseline and the topology method", 32, True)
    for x, colour, words in ((40, ORANGE, "S0: trained classifier (baseline)"), (430, BLUE, "S2: topology")):
        draw.rectangle((x * S, 80 * S, (x + 18) * S, 98 * S), fill=colour)
        text((x + 28, 89), words, 19, anchor="lm")
    for i, (heading, meaning, s0, s2, end, style) in enumerate(COMPARED):
        left, width = 40 + i * 490, 330
        text((left, 134), heading, 23, True)
        for j, line in enumerate(meaning.split("\n")):
            text((left, 166 + 23 * j), line, 16.5, fill=MUTED)
        for j, (value, colour) in enumerate(((s0, ORANGE), (s2, BLUE))):
            y, best = 232 + 58 * j, value == max(s0, s2)
            length = value / end * width
            draw.rounded_rectangle((left * S, y * S, (left + width) * S, (y + 42) * S), 4 * S, fill="#f0f0f0")
            draw.rounded_rectangle((left * S, y * S, (left + length) * S, (y + 42) * S), 4 * S, fill=colour)
            text((left + width + 12, y + 21), style.format(value), 23, best, INK if best else MUTED, "lm")
    text((40, 374), "Longer is better in all three. Topology finds more of the right objects, the baseline outlines real mitochondria better.", 18, fill=MUTED)
    save(image, path)


# ---------------------------------------------------------------- from a recording

class Example:
    def __init__(self, movie, folder):
        from recording import FrameReader, Recording
        self.recording = Recording(movie, folder)
        file = lambda ending: folder / f"{self.recording.name}_{ending}"
        self.clean, self.labels = FrameReader(file("mito_norm.tif")), FrameReader(file("mito_labels.tif"))
        self.spots = pd.read_csv(file("snt_mitolandscape_tracks.csv"))
        self.row = {(r.FRAME, r.label_id): r for r in self.spots.itertuples()}
        self.pixel_um = self.recording.voxel_um[2]
        self.path = {track: s.sort_values("FRAME")[["FRAME", "POSITION_Z", "POSITION_Y", "POSITION_X"]].to_numpy() for track, s in self.spots.groupby("TRACK_ID")}

    def raw(self, t):
        """The original frame, moved to where the cell is in the first one."""
        return self.recording.from_raw(self.recording.movie.read(t), (0, 0, 0), t)


def stretched(image, inside=None):
    """Grey picture from dark (first %) to bright (last 0.3%)."""
    low, high = np.percentile(image if inside is None else image[inside], (1, 99.7))
    return (np.clip((image - low) / max(high - low, 1), 0, 1) ** 0.7 * 255).astype(np.uint8)


def coloured(plain, seen, size, colour_of, fill=False):
    """The picture with the outline of each object, or with the whole object, in its colour."""
    large = enlarge(seen, size)
    edge = np.ones(large.shape, bool) if fill else cv2.dilate(find_boundaries(large, mode="inner").astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    # one pixel of the line lies outside the object
    large = np.where(large > 0, large, cv2.dilate(large.astype(np.float32), np.ones((2, 2), np.uint8)).astype(large.dtype))
    picture = plain.copy()
    for n in np.unique(seen[seen > 0]):
        picture[edge & (large == n)] = colour_of(int(n))
    return picture


def rgb(gray):
    return np.repeat(gray[..., None], 3, axis=2)


def draw_steps(example, path, frame=None):
    rec = example.recording
    t = rec.calm_frame() if frame is None else frame
    raw, clean, labels = example.raw(t), example.clean.read(t), example.labels.read(t)
    whole, cell = rec.movie.read(t).max(0), rec.mask.any(0)
    flat_raw, flat_clean, seen, cell = upright([raw.max(0), clean.max(0), labels_from_above(raw, labels), cell.astype(np.uint8)])
    width = 720
    height = round(width * seen.shape[0] / seen.shape[1])
    size = (width, height)
    track = lambda n: track_colour(example.row[t, n].TRACK_ID)[::-1] if (t, n) in example.row else (200, 200, 200)
    farthest = np.percentile([r.geodesic_soma_dist_um for (f, _), r in example.row.items() if f == t], 98)

    def place(n):
        if (t, n) not in example.row:
            return (200, 200, 200)
        share = min(example.row[t, n].geodesic_soma_dist_um / farthest, 1)
        return tuple(int(v) for v in NEAR + share * (FAR - NEAR))

    plain = rgb(enlarge(stretched(flat_raw), size))
    masked = plain.copy()
    masked[find_boundaries(enlarge(cell, size), mode="thick")] = (255, 255, 255)
    body = rgb((enlarge(cell, size) * 60).astype(np.uint8))
    tiles = [("1. Record", "The original image, seen from above. The box is our cell.", field(rec, whole, t, width, height)),
             ("2. Find the cell", "White line: the cell we measure.", masked),
             ("3. Clean", "Haze removed, brightness evened out.", rgb(enlarge(grey(flat_clean, 0.7), size))),
             ("4. Find the mitochondria", "ilastik marks them, touching ones are split.", coloured(plain, seen, size, lambda n: (244, 114, 48))),
             ("5. Follow", "The same color in every frame = the same mitochondrion.", coloured(plain, seen, size, track)),
             ("6. Measure", "Here: distance from the cell body, yellow = near, blue = far.", coloured(body, seen, size, place, fill=True))]
    gap, head = 24, 74
    page = Image.new("RGB", (2 * width + 3 * gap, 3 * (height + head + gap) + 40), WHITE)
    draw = ImageDraw.Draw(page)
    for i, (title, words, picture) in enumerate(tiles):
        x, y = gap + i % 2 * (width + gap), 8 + i // 2 * (height + head + gap)
        draw.text((x, y + 6), title, font=font(26, True), fill=INK)
        draw.text((x, y + 40), words, font=font(19), fill=MUTED)
        page.paste(Image.fromarray(np.ascontiguousarray(picture)), (x, y + head))
    y, bar = page.height - 30, 10 / (example.pixel_um * seen.shape[1]) * width
    draw.line((gap, y, gap + bar, y), fill=INK, width=5)
    draw.text((gap + bar + 12, y), "10 µm (pictures 2 to 6)", font=font(19), fill=INK, anchor="lm")
    page.quantize(256, dither=Image.Dither.NONE).save(path, optimize=True)
    print(f"{path.name}: frame {t}, {len(np.unique(labels)) - 1} objects, {path.stat().st_size / 1e6:.2f} MB")


def slices_around(z, voxel_um, n, reach_um):
    reach = max(round(reach_um / voxel_um[0]), 1)
    return slice(max(int(z) - reach, 0), min(int(z) + reach + 1, n))


def field(rec, whole, t, width, height):
    """The whole image, fitted into a picture of this size, with a box around the cell."""
    start = np.round(rec.crop - rec.drift[t]).astype(int)[1:]
    turned = rec.mask.shape[1] > 1.3 * rec.mask.shape[2]                    # as upright() does with the others
    (y, x), (h, w) = (start, rec.mask.shape[1:])
    if turned:
        whole, (y, x), (h, w) = whole.T, (x, y), (w, h)
    scale = min(width / whole.shape[1], height / whole.shape[0])
    small = rgb(enlarge(stretched(whole), (round(whole.shape[1] * scale), round(whole.shape[0] * scale))))
    small = np.ascontiguousarray(small)
    corners = [tuple(int(round(v * scale)) for v in corner) for corner in ((x, y), (x + w, y + h))]
    cv2.rectangle(small, *corners, (244, 114, 48), 3)
    tile = np.full((height, width, 3), 255, np.uint8)
    top, left = (height - small.shape[0]) // 2, (width - small.shape[1]) // 2
    tile[top:top + small.shape[0], left:left + small.shape[1]] = small
    return tile


def draw_loop(example, path, at):
    rec, (first, z, y, x) = example.recording, at
    side = min(round(LOOP_UM / example.pixel_um), *rec.mask.shape[1:])
    y, x = (int(np.clip(v, 0, n - side)) for v, n in zip((y, x), rec.mask.shape[1:]))
    box = slices_around(z, rec.voxel_um, len(rec.mask), LOOP_SLICES_UM), slice(y, y + side), slice(x, x + side)
    frames = range(first, min(first + LOOP_FRAMES, rec.n_frames))
    raw = np.stack([ndimage.gaussian_filter(example.raw(t)[box].astype(float).mean(0), LOOP_SMOOTH_PX) for t in frames])
    low, high = np.percentile(raw, (25, 99.7))
    raw = (np.clip((raw - low) / max(high - low, 1e-6), 0, 1) * 255).astype(np.uint8)
    zoom, head = max(round(420 / side), 1), 34
    size, pages = (side * zoom, side * zoom), []
    for i, t in enumerate(frames):
        seen = labels_from_above(example.raw(t)[box], example.labels.read(t)[box])
        plain = rgb(cv2.resize(raw[i], size, interpolation=cv2.INTER_CUBIC))
        colour = lambda n: track_colour(example.row[t, n].TRACK_ID)[::-1] if (t, n) in example.row else (200, 200, 200)
        drawn = np.ascontiguousarray(coloured(plain, seen, size, colour))
        for track in {example.row[t, n].TRACK_ID for n in np.unique(seen[seen > 0]) if (t, n) in example.row}:
            way = example.path[track]
            way = way[(way[:, 0] <= t) & (way[:, 0] > t - TRAIL_FRAMES)]
            points = [(int((b / example.pixel_um - x + 0.5) * zoom), int((a / example.pixel_um - y + 0.5) * zoom)) for _, _, a, b in way]
            for a, b in zip(points, points[1:]):
                cv2.line(drawn, a, b, track_colour(track)[::-1], 2, cv2.LINE_AA)
        page = Image.new("RGB", (2 * size[0] + 12, size[1] + head), WHITE)
        page.paste(Image.fromarray(plain), (0, head))
        page.paste(Image.fromarray(drawn), (size[0] + 12, head))
        draw = ImageDraw.Draw(page)
        draw.text((4, 6), f"the recording, {i * rec.interval_s / 60:.1f} min", font=font(18, True), fill=INK)
        draw.text((size[0] + 16, 6), "found and followed", font=font(18, True), fill=INK)
        draw.line((10, page.height - 14, 10 + 5 / example.pixel_um * zoom, page.height - 14), fill=WHITE, width=4)
        draw.text((14 + 5 / example.pixel_um * zoom, page.height - 14), " 5 µm", font=font(17, True), fill=WHITE, anchor="lm")
        pages.append(page)
    for colours, count in ((128, 1.0), (64, 1.0), (48, 1.0), (32, 1.0), (32, 0.8), (24, 0.8), (24, 0.6), (16, 0.6), (16, 0.4)):
        used = [page.quantize(colours, dither=Image.Dither.NONE) for page in pages[:max(round(count * len(pages)), 2)]]
        used[0].save(path, save_all=True, append_images=used[1:], duration=[LOOP_MS] * (len(used) - 1) + [900], loop=0, optimize=True)
        if path.stat().st_size <= LARGEST_BYTES:
            break
    print(f"{path.name}: frames {first} to {first + len(used) - 1}, slices {box[0].start} to {box[0].stop - 1}, window at y {y}, x {x}, {side} px, {colours} colours, {path.stat().st_size / 1e6:.2f} MB")


def save(image, path):
    image.resize((image.width // S, image.height // S), Image.Resampling.LANCZOS).quantize(256, dither=Image.Dither.NONE).save(path, optimize=True)
    print(f"{path.name}: {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
