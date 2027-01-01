#!/usr/bin/env python3
"""Shared look of the charts: colours, fonts, axes and dots. Used by describe_run.py and plot_time_series.py."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BLUE, ORANGE, INK, MUTED, GRID, WHITE = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4", "#ffffff"
FONT_FOLDERS = ("/usr/share/fonts/dejavu-sans-fonts", "/usr/share/fonts/dejavu", "/usr/share/fonts/truetype/dejavu")
DOT_SIZES = range(8, 4, -1)     # radius in pixels, the largest that fits


def font(size, bold=False):
    for folder in FONT_FOLDERS:
        path = Path(folder) / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size)


def ticks(highest):
    """Round numbers from 0 to just above the highest value, at most about five."""
    highest = highest if highest > 0 else 1
    power = 10 ** np.floor(np.log10(highest))
    step = next(s for s in (power / 5, power / 2, power, power * 2) if highest / s <= 5)
    return np.arange(0, highest + step * 0.999, step)


def dot_chart(path, heading, note, panels, columns, panel_size):
    """
    One picture with a panel per measure, every recording a dot and a black bar at the median.
    panels: [(title, unit, [(row name, values, colour), ...]), ...]
    """
    width, height = panel_size
    lines = -(-len(panels) // columns)
    image = Image.new("RGB", (width * columns + 60, height * lines + 120), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((40, 24), heading, font=font(34, True), fill=INK)
    draw.text((40, 70), note, font=font(21), fill=MUTED)
    for i, panel in enumerate(panels):
        x, y = 40 + i % columns * width, 120 + i // columns * height
        dot_panel(draw, (x, y, x + width - 50, y + height - 30), *panel)
    image.save(path)


def dot_panel(draw, box, title, unit, rows):
    x0, y0, x1, y1 = box
    draw.text((x0, y0), title, font=font(26, True), fill=INK)
    draw.text((x0, y0 + 34), unit, font=font(20), fill=MUTED)
    marks = ticks(max((v for _, values, _ in rows for v in values), default=1))
    left, top, bottom = x0 + (290 if rows[0][0] else 10), y0 + 74, y1 - 34
    scale = (x1 - left - 20) / marks[-1]
    for v in marks:
        x = left + v * scale
        draw.line((x, top, x, bottom), fill=GRID, width=2)
        draw.text((x, bottom + 6), f"{v:g}" if v < 1 else f"{v:,.4g}", font=font(18), fill=MUTED, anchor="ma")

    row_height = (bottom - top) / len(rows)
    fits = lambda r: all(abs(y) <= row_height / 2 - r for _, values, _ in rows for _, y in spread_dots(values, scale, r))
    radius = next((r for r in DOT_SIZES if fits(r)), DOT_SIZES.stop)
    for i, (name, values, colour) in enumerate(rows):
        middle = top + row_height * (i + 0.5)
        if name:
            draw.text((x0, middle), f"{name}, n={len(values)}", font=font(19), fill=INK, anchor="lm")
        if not values:
            draw.text((left + 10, middle), "no comparable recordings", font=font(18), fill=MUTED, anchor="lm")
            continue
        for x, y in spread_dots(values, scale, radius):
            x, y = left + x, middle + float(np.clip(y, -row_height / 2 + radius, row_height / 2 - radius))
            for r, fill in ((radius + 1, WHITE), (radius - 1, colour)):     # a white rim keeps touching dots apart
                draw.ellipse((x - r, y - r, x + r, y + r), fill=fill)
        x, half = left + float(np.median(values)) * scale, min(row_height / 2 - 3, 46)
        draw.line((x, middle - half, x, middle + half), fill=INK, width=4)


def spread_dots(values, scale, radius):
    """Move dots up or down until none overlap: (x, y) for each value."""
    placed = []
    for value in sorted(values):
        x = value * scale
        for k in range(200):
            y = (k + 1) // 2 * (1 if k % 2 else -1) * radius
            if all((x - a) ** 2 + (y - b) ** 2 >= (2 * radius) ** 2 for a, b in placed):
                break
        placed.append((x, y))
    return placed
