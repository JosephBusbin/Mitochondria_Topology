#!/usr/bin/env python3
"""
Stage 5A: follow each mitochondrion through time.

  1. Measure every object that Stage 4 found: position, volume, brightness.
  2. Link the objects of each frame to those of the next, so that all links together cost the least
     (cost = distance, raised if the volumes differ). This is the method of Jaqaman et al. 2008.
  3. Close gaps: link the end of a track to a start one or two frames later, if they are close.
  4. Keep tracks that are long enough.

Splits and merges are not looked for: they cannot be told apart reliably in these recordings.

Reads from the work folder:  <movie>_mito_labels.tif, <movie>_mito_norm.tif, <movie>_provenance.json
Writes to the work folder:
  <movie>_spots.csv    one line per object and frame (only objects in kept tracks)
  <movie>_edges.csv    one line per link
  <movie>_tracks.csv   one line per track
  <movie>_tracks.xml   the same for Fiji: Plugins > Tracking > Load a TrackMate file

  python scripts/stage5a_track.py --config pipeline_config.yaml --movie-id MOVIE --work-dir DIR
"""

# ------------------------------------------------------------------ settings you can tune
MAX_LINK_UM = 2.5           # farthest a mitochondrion may move from one frame to the next
VOLUME_WEIGHT = 1.0         # how much a change of volume adds to the cost; 0 = distance only
MAX_MISSING_FRAMES = 2      # an object may be missing for this many frames; 0 = do not close gaps
MAX_GAP_UM = 3.0            # and may have moved this far meanwhile
MIN_TRACK_SPOTS = 4         # shorter tracks are dropped
# ---------------------------------------------------------------------------------------

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from settings import load_config, use_settings
from tiff_io import read_tiff

NEVER = 1e6                 # cost of a link that is not allowed
XYZ = ("POSITION_X", "POSITION_Y", "POSITION_Z")

SPOT_COLUMNS = ["ID", "NAME", "FRAME", "POSITION_T", *XYZ, "MEAN_INTENSITY_CH1", "MEAN_INTENSITY_CH2", "MAX_INTENSITY_CH2",
                "TOTAL_INTENSITY_CH2", "RADIUS", "VOLUME", "QUALITY", "label_id", "TRACK_ID"]
LINK_COLUMNS = ["TRACK_ID", "SPOT_SOURCE_ID", "SPOT_TARGET_ID", "LINK_COST", "DISPLACEMENT", "VELOCITY",
                "DIRECTION_X", "DIRECTION_Y", "DIRECTION_Z", "EDGE_TIME", "EVENT_TYPE"]
TRACK_COLUMNS = ["TRACK_ID", "NUMBER_SPOTS", "NUMBER_GAPS", "TRACK_DURATION", "TRACK_DISPLACEMENT",
                 "TOTAL_DISTANCE_TRAVELED", "CONFINEMENT_RATIO", "TRACK_MEAN_SPEED", "TRACK_MAX_SPEED"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--movie-id", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    used = use_settings(load_config(args.config), sys.modules[__name__])
    file = lambda ending: args.work_dir / f"{args.movie_id}_{ending}"

    record = json.loads(file("provenance.json").read_text())
    if "stage4_segmentation_metrics" not in record:         # S2 stores there how far its labels are from the images
        sys.exit(f"[ERROR] {args.movie_id}: Stage 4's part of the record is missing. Run Stage 4 again")
    size = record["calibration"]
    labels, _ = read_tiff(file("mito_labels.tif"), axes="TZYX")
    image, _ = read_tiff(file("mito_norm.tif"), axes="TZYX")

    frames = find_spots(labels, image, size, record["stage4_segmentation_metrics"].get("rest_zyx_px"))
    links = link_frames(frames)
    links += close_gaps(frames, links)
    tracks = build_tracks(frames, links)

    spots = [spot for frame in frames for spot in frame if "TRACK_ID" in spot]
    links = [link for link in links if "TRACK_ID" in link]
    write_table(file("spots.csv"), SPOT_COLUMNS, spots)
    write_table(file("edges.csv"), LINK_COLUMNS, links)
    write_table(file("tracks.csv"), TRACK_COLUMNS, [describe(number, track, links, size["dt_s"]) for number, track, links in tracks])
    write_trackmate_file(file("tracks.xml"), args.movie_id, size, labels.shape, frames, tracks)

    record.setdefault("settings", {}).update(used)
    record["stage5_tracking_summary"] = {"total_tracks_filtered": len(tracks), "total_spots_tracked": len(spots), "total_edges": len(links)}
    file("provenance.json").write_text(json.dumps(record, indent=2))
    print(f"[{args.movie_id}] Stage 5A done: {len(tracks)} tracks, {len(spots)} spots, {len(links)} links")
    return 0


def find_spots(labels, image, size, rest=None):
    """
    A list of spots for every frame. The column names are those of TrackMate.
    rest: for each frame, what to add to a place (z, y, x) in voxels, if the labels fit the images only to the nearest voxel.
    """
    dx, dy, dz = size["dx_um"], size["dy_um"], size["dz_um"]
    frames, number = [], 0
    for t, frame in enumerate(labels):
        spots = []
        for label, box in enumerate(ndimage.find_objects(frame), start=1):
            if box is None:
                continue
            inside = frame[box] == label
            z, y, x = np.argwhere(inside).mean(axis=0) + [s.start for s in box] + (rest[t] if rest else np.zeros(3))
            voxels = int(inside.sum())
            values = image[t][box][inside]
            mean, volume = float(values.mean()), voxels * (dx * dy * dz)
            spots.append({
                "ID": number, "NAME": f"Spot_{number}", "FRAME": t, "POSITION_T": round(t * size["dt_s"], 2),
                "POSITION_X": round(float(x * dx), 4), "POSITION_Y": round(float(y * dy), 4), "POSITION_Z": round(float(z * dz), 4),
                "MEAN_INTENSITY_CH1": label,        # TrackMate has no column for the label, so it goes here
                "MEAN_INTENSITY_CH2": round(mean, 2),
                "MAX_INTENSITY_CH2": round(float(values.max()), 2),
                "TOTAL_INTENSITY_CH2": round(mean * voxels, 2),
                "RADIUS": round((3 * volume / (4 * math.pi)) ** (1 / 3), 4),
                "VOLUME": round(volume, 4),
                "QUALITY": round(mean * math.log1p(voxels), 2),
                "label_id": label,
            })
            number += 1
        frames.append(spots)
    return frames


def link_frames(frames):
    """The cheapest set of links between each frame and the next."""
    links = []
    for now, later in zip(frames, frames[1:]):
        if not now or not later:
            continue
        distance = cdist(positions(now), positions(later))
        a, b = (np.array([s["VOLUME"] for s in spots], np.float32) for spots in (now, later))
        change = np.abs(a[:, None] - b) / np.maximum(1e-5, np.maximum(a[:, None], b))
        cost = np.where(distance <= MAX_LINK_UM, distance * (1 + VOLUME_WEIGHT * change), NEVER)
        links += [make_link(now[i], later[j], distance[i, j], cost[i, j], "FRAME_LINK")
                  for i, j in zip(*linear_sum_assignment(cost)) if distance[i, j] <= MAX_LINK_UM]
    return links


def close_gaps(frames, links):
    """Link track ends to track starts that follow after a few frames without the object."""
    has_next = {link["SPOT_SOURCE_ID"] for link in links}
    has_previous = {link["SPOT_TARGET_ID"] for link in links}
    ends = [s for frame in frames[:-1] for s in frame if s["ID"] not in has_next]
    starts = [s for frame in frames[1:] for s in frame if s["ID"] not in has_previous]
    if not ends or not starts or MAX_MISSING_FRAMES < 1:
        return []

    # Only ends and starts with the right number of frames between them can match, so the rest is never calculated
    distance = np.full((len(ends), len(starts)), NEVER, np.float32)
    end_frame, start_frame = (np.array([s["FRAME"] for s in spots]) for spots in (ends, starts))
    where_end, where_start = positions(ends), positions(starts)
    for t in np.unique(end_frame):
        rows = np.flatnonzero(end_frame == t)
        columns = np.flatnonzero((start_frame > t + 1) & (start_frame <= t + 1 + MAX_MISSING_FRAMES))
        near = cdist(where_end[rows], where_start[columns])
        distance[np.ix_(rows, columns)] = np.where(near <= MAX_GAP_UM, near, NEVER)
    return [make_link(ends[i], starts[j], distance[i, j], distance[i, j], "GAP_CLOSE")
            for i, j in zip(*linear_sum_assignment(distance)) if distance[i, j] <= MAX_GAP_UM]


def positions(spots):
    return np.array([[s[axis] for axis in XYZ] for s in spots])


def make_link(a, b, distance, cost, kind):
    distance = float(distance)
    link = {"SPOT_SOURCE_ID": a["ID"], "SPOT_TARGET_ID": b["ID"], "LINK_COST": round(float(cost), 4),
            "DISPLACEMENT": round(distance, 4), "VELOCITY": round(distance / max(1e-5, b["POSITION_T"] - a["POSITION_T"]), 4)}
    for axis in XYZ:
        link[axis.replace("POSITION", "DIRECTION")] = round((b[axis] - a[axis]) / max(1e-5, distance), 4)
    link.update(EDGE_TIME=round(0.5 * (a["POSITION_T"] + b["POSITION_T"]), 2), EVENT_TYPE=kind)
    return link


def build_tracks(frames, links):
    """Follow the links from every start. Kept tracks are numbered: (number, its spots, its links)."""
    spots = {s["ID"]: s for frame in frames for s in frame}
    following = {link["SPOT_SOURCE_ID"]: link["SPOT_TARGET_ID"] for link in links}
    later_parts = set(following.values())
    tracks = []
    for first in spots:
        if first in later_parts:
            continue
        track = [first]
        while track[-1] in following:
            track.append(following[track[-1]])
        if len(track) >= MIN_TRACK_SPOTS:
            for spot in track:
                spots[spot]["TRACK_ID"] = len(tracks)
            tracks.append((len(tracks), [spots[s] for s in track], []))
    for link in links:
        number = spots[link["SPOT_SOURCE_ID"]].get("TRACK_ID")
        if number is not None:
            link["TRACK_ID"] = number
            tracks[number][2].append(link)
    return tracks


def describe(number, track, links, dt_s):
    first, last = positions([track[0], track[-1]])
    direct = round(float(np.linalg.norm(last - first)), 4)
    travelled = round(float(sum(link["DISPLACEMENT"] for link in links)), 4)
    speeds = [link["VELOCITY"] for link in links]
    return {
        "TRACK_ID": number,
        "NUMBER_SPOTS": len(track),
        "NUMBER_GAPS": sum(link["EVENT_TYPE"] == "GAP_CLOSE" for link in links),
        "TRACK_DURATION": round((track[-1]["FRAME"] - track[0]["FRAME"]) * dt_s, 2),
        "TRACK_DISPLACEMENT": direct,
        "TOTAL_DISTANCE_TRAVELED": travelled,
        "CONFINEMENT_RATIO": round(direct / max(1e-5, travelled), 4) if travelled > 0 else 0.0,     # 1 = moved in a straight line
        "TRACK_MEAN_SPEED": round(float(np.mean(speeds)), 4),
        "TRACK_MAX_SPEED": round(float(np.max(speeds)), 4),
    }


def write_table(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, columns)
        table.writeheader()
        table.writerows(rows)


def write_trackmate_file(path, movie, size, shape, frames, tracks):
    """TrackMate 7's own format."""
    fields = lambda row, columns: " ".join(f'{c}="{row[c]}"' for c in columns)
    spot_columns = ["QUALITY", "POSITION_T", *XYZ, "FRAME", "RADIUS", "VOLUME", "MEAN_INTENSITY_CH1", "MEAN_INTENSITY_CH2"]
    link_columns = ["SPOT_SOURCE_ID", "SPOT_TARGET_ID", "LINK_COST", "DISPLACEMENT", "VELOCITY", "EDGE_TIME"]
    n_t, n_z, n_y, n_x = shape

    lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<TrackMate version="7.14.0">', '  <Model spatialunits="um" timeunits="s">',
             f'    <AllSpots nspots="{sum(len(track) for _, track, _ in tracks)}">']
    for t, frame in enumerate(frames):
        lines.append(f'      <SpotsInFrame frame="{t}">')
        lines += [f'        <Spot ID="{s["ID"]}" name="{s["NAME"]}" ' + fields(s, spot_columns) + ' VISIBILITY="1" />'
                  for s in frame if "TRACK_ID" in s]
        lines.append("      </SpotsInFrame>")
    lines += ["    </AllSpots>", "    <AllTracks>"]
    for number, _, links in tracks:
        lines.append(f'      <Track name="Track_{number}" TRACK_ID="{number}">')
        lines += [f"        <Edge {fields(link, link_columns)} />" for link in links]
        lines.append("      </Track>")
    lines += ["    </AllTracks>", "    <FilteredTracks>"]
    lines += [f'      <TrackID TRACK_ID="{number}" />' for number, _, _ in tracks]
    lines += ["    </FilteredTracks>", "  </Model>",
              f'  <Settings><ImageData filename="{movie}_mito_norm.tif" width="{n_x}" height="{n_y}" nslices="{n_z}" nframes="{n_t}" '
              f'pixelwidth="{size["dx_um"]}" pixelheight="{size["dy_um"]}" voxeldepth="{size["dz_um"]}" timeinterval="{size["dt_s"]}" /></Settings>',
              "</TrackMate>"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
