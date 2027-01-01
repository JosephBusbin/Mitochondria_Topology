#!/usr/bin/env python3
"""
Stage 5B: where in the cell each mitochondrion lies, and what shape it has.

  1. Find the cell body: the thickest part of the cell mask, plus a margin.
  2. Measure for every voxel of the cell how far it is from the cell body, along the inside of the cell. Where the mask
     has gaps, the way goes in a straight line to the nearest piece. These bridges do not count as cell volume.
  3. Divide the rest of the cell into processes, and mark the far end as endfoot.
  4. Look up position, compartment, shape and direction of movement for every object that Stage 5A tracked.
  5. Add up cell and mitochondria volume along the process, in steps of STEP_UM.

The measures follow MitoLandscape (Negri, Fernandez and Borrell 2025).

Reads from the work folder:  <movie>_cell_mask.tif, _mito_labels.tif, _spots.csv, _edges.csv, _provenance.json
Writes to the work folder:
  <movie>_snt_mitolandscape_tracks.csv   the spots table with the new columns
  <movie>_process_0.5um_profile.csv      volumes along the process
  <movie>_arbor.swc                      the centre line of the cell, for Fiji's SNT plugin

  python scripts/stage5b_profile.py --config pipeline_config.yaml --movie-id MOVIE --work-dir DIR
"""

# ------------------------------------------------------------------ settings you can tune
BODY_THICKNESS_SHARE = 0.5  # the cell body is where the cell is at least this share of its largest thickness ...
BODY_MARGIN_UM = 1.5        # ... plus this margin
MIN_PROCESS_UM = 5.0        # shorter processes count as cell body
ENDFOOT_SHARE = 0.85        # endfoot = beyond this share of the largest distance ...
ENDFOOT_MIN_UM = 10.0       # ... in cells that reach at least this far
STEP_UM = 0.5               # step for the volumes along the process
BRIDGE_RADIUS_UM = 1.0      # thickness of the bridge across a gap in the mask; hardly matters
MOVING_UM_PER_S = 0.02      # slower objects count as not moving

ROD_MIN_UM = 1.0            # longer objects are rods, shorter ones puncta
NETWORK_MIN_UM = 2.5        # objects longer than this ...
NETWORK_MIN_VOXELS = 25     # ... and with more voxels are networks
# ---------------------------------------------------------------------------------------

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import skfmm
from scipy import ndimage

from settings import load_config, use_settings
from tiff_io import read_tiff

OUTSIDE, BODY, APICAL, BASAL, ENDFOOT = range(5)
NAMES = ("outside_cell", "soma", "apical_process", "basal_process", "endfoot")
CENTRE_LINE_STEP_UM = 1.0
SAMPLED_VOXELS = 64         # the centre and length of a large object are measured on this many of its voxels


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--movie-id", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    used = use_settings(load_config(args.config), sys.modules[__name__])
    file = lambda ending: args.work_dir / f"{args.movie_id}_{ending}"

    record = json.loads(file("provenance.json").read_text())
    size = record["calibration"]
    voxel_um = (size["dz_um"], size["dy_um"], size["dx_um"])
    margin_um = record["settings"]["stage3_preprocess"]["GATE_MARGIN_UM"]
    cell = read_tiff(file("cell_mask.tif"), axes="ZYX")[0] > 0
    labels, _ = read_tiff(file("mito_labels.tif"), axes="TZYX")

    bridged, gaps_um = bridge_gaps(cell, voxel_um)
    body, compartment, distance = divide_cell(cell, bridged, voxel_um)
    if gaps_um:
        print(f"[{args.movie_id}] bridged gaps in the cell mask: " + ", ".join(f"{gap:.1f}" for gap in gaps_um) + " um")
    write_centre_line(file("arbor.swc"), args.movie_id, cell, body, distance, voxel_um)

    objects = measure_objects(labels, voxel_um, cell, compartment, distance, margin_um)
    spots = [{**row, **objects[int(row["FRAME"]), int(row["label_id"])]} for row in read_table(file("spots.csv"))]
    add_movement(spots, read_table(file("edges.csv")), size["dt_s"])
    write_table(file("snt_mitolandscape_tracks.csv"), spots)
    write_table(file("process_0.5um_profile.csv"), volumes_along_process(labels, cell, distance, voxel_um))

    record.setdefault("settings", {}).update(used)
    record["stage5_tracking_and_mitolandscape_summary"] = {**summary(spots, objects), "bridged_gaps_um": [round(gap, 1) for gap in gaps_um]}
    file("provenance.json").write_text(json.dumps(record, indent=2))
    print(f"[{args.movie_id}] Stage 5B done: {len(spots)} spots placed")
    return 0


def divide_cell(cell, bridged, voxel_um):
    """The cell body, the compartment of every voxel, and its distance from the cell body in um. bridged: the cell without gaps"""
    thickness = ndimage.distance_transform_edt(cell, sampling=voxel_um)
    body = largest_piece(thickness >= BODY_THICKNESS_SHARE * (thickness.max() or 1.0))
    body = (ndimage.distance_transform_edt(~body, sampling=voxel_um) <= BODY_MARGIN_UM) & bridged
    distance = distance_inside(bridged, body, voxel_um)
    farthest = float(distance.max()) or 1.0

    compartment = np.where(body, BODY, OUTSIDE).astype(np.uint8)
    middle_y = np.argwhere(body)[:, 1].mean() if body.any() else 0.0
    processes, count = ndimage.label(bridged & ~body)
    for number in range(1, count + 1):
        process = processes == number
        if np.ptp(distance[process]) < MIN_PROCESS_UM:
            compartment[process] = BODY
            body[process] = True
        else:
            # Assumes that the apical side is up in the image
            compartment[process] = APICAL if np.argwhere(process)[:, 1].mean() < middle_y else BASAL
            if farthest >= ENDFOOT_MIN_UM:
                compartment[process & (distance >= ENDFOOT_SHARE * farthest)] = ENDFOOT
    distance = distance_inside(bridged, body, voxel_um)        # again, because the body may have grown
    return body & cell, np.where(cell, compartment, OUTSIDE).astype(np.uint8), np.where(cell, distance, 0)


def bridge_gaps(cell, voxel_um):
    """Joins every separate piece of the mask to the nearest other piece in a straight line. Also returns the lengths of the gaps."""
    pieces, count = ndimage.label(cell)
    if count < 2:
        return cell, []
    scale, bridged, gaps_um = np.array(voxel_um), cell.copy(), []
    joined = pieces == np.bincount(pieces[cell]).argmax()
    while (cell & ~joined).any():
        away, nearest = ndimage.distance_transform_edt(~joined, sampling=voxel_um, return_indices=True)
        start = np.unravel_index(np.where(cell & ~joined, away, np.inf).argmin(), cell.shape)
        end = nearest[(slice(None), *start)]
        draw_line(bridged, np.array(start) * scale, end * scale, max(BRIDGE_RADIUS_UM, *voxel_um), scale)
        joined |= pieces == pieces[start]
        gaps_um.append(float(away[start]))
    return bridged, gaps_um


def draw_line(mask, a, b, radius_um, voxel_um):
    """Sets all voxels within this distance from the line between two places (um)."""
    low = np.maximum(np.floor((np.minimum(a, b) - radius_um) / voxel_um).astype(int), 0)
    high = np.minimum(np.ceil((np.maximum(a, b) + radius_um) / voxel_um).astype(int) + 1, mask.shape)
    places = np.stack(np.mgrid[tuple(slice(*side) for side in zip(low, high))], axis=-1) * voxel_um
    share = np.clip((places - a) @ (b - a) / ((b - a) ** 2).sum(), 0, 1)
    mask[tuple(slice(*side) for side in zip(low, high))] |= np.linalg.norm(places - a - share[..., None] * (b - a), axis=-1) <= radius_um


def largest_piece(mask):
    pieces, count = ndimage.label(mask)
    if count < 2:
        return mask
    sizes = np.bincount(pieces.ravel())
    sizes[0] = 0
    return pieces == sizes.argmax()


def distance_inside(cell, body, voxel_um):
    """Distance from the cell body in um, following the bends of the cell. 0 in the body, and in parts that do not touch it."""
    if not body.any() or not (cell & ~body).any():
        return np.zeros(cell.shape, np.float32)
    side = np.where(body, -1, 1).astype(np.float32)         # the distance is measured from where the sign changes
    try:
        distance = skfmm.distance(np.ma.MaskedArray(side, mask=~cell), dx=voxel_um)
    except ValueError:                                      # nothing touches the body
        return np.zeros(cell.shape, np.float32)
    return np.maximum(np.ma.filled(distance, 0), 0).astype(np.float32)


def measure_objects(labels, voxel_um, cell, compartment, distance, margin_um):
    """
    Shape and place of every object, by (frame, label). Stage 3 keeps a margin around the cell, so an object's centre can
    lie just outside the mask. It is then moved to the nearest voxel of the cell; farther out it counts as outside.
    """
    dz, dy, dx = voxel_um
    from_cell, nearest = ndimage.distance_transform_edt(~cell, sampling=voxel_um, return_indices=True)
    objects = {}
    for t, frame in enumerate(labels):
        for label, box in enumerate(ndimage.find_objects(frame), start=1):
            if box is None:
                continue
            voxels = np.argwhere(frame[box] == label)
            centre, length = centre_and_length(voxels, voxel_um)
            centre = tuple(int(c) + s.start for c, s in zip(centre, box))
            if not cell[centre] and from_cell[centre] <= margin_um:
                centre = tuple(int(axis[centre]) for axis in nearest)
            place = int(compartment[centre])
            objects[t, label] = {
                "barycenter_x_um": round(centre[2] * dx, 4), "barycenter_y_um": round(centre[1] * dy, 4),
                "barycenter_z_um": round(centre[0] * dz, 4),
                "barycenter_z_px": centre[0], "barycenter_y_px": centre[1], "barycenter_x_px": centre[2],
                "geodesic_soma_dist_um": round(float(distance[centre]), 4) if cell[centre] else math.nan,
                "compartment_id": place, "compartment_name": NAMES[place],
                "morphology_class": shape_class(len(voxels), length),
                "branch_length_um": round(length, 4),
                "volume_um3": round(len(voxels) * (dx * dy * dz), 4),
            }
    return objects


def centre_and_length(voxels, voxel_um):
    """The voxel with the smallest total distance to all others, and the largest distance between two voxels."""
    if len(voxels) <= 3:
        return voxels[len(voxels) // 2], float(len(voxels) * voxel_um[2])
    if len(voxels) > SAMPLED_VOXELS:
        voxels = voxels[np.linspace(0, len(voxels) - 1, SAMPLED_VOXELS, dtype=int)]
    points = voxels * np.array(voxel_um, np.float32)
    apart = np.linalg.norm(points[:, None] - points[None], axis=2)
    return voxels[apart.sum(axis=1).argmin()], float(apart.max())


def shape_class(voxels, length_um):
    if voxels > NETWORK_MIN_VOXELS and length_um > NETWORK_MIN_UM:
        return "network"
    return "rod" if length_um >= ROD_MIN_UM else "punctus"


def add_movement(spots, links, dt_s):
    """Speed along the cell since the previous frame: positive = away from the cell body."""
    by_id = {row["ID"]: row for row in spots}
    for row in spots:                                       # the first spot of a track has no previous frame
        row.update(signed_geodesic_velocity_um_s=0.0, transport_state="STATIONARY_DOCKED")
    for link in links:
        a, b = by_id[link["SPOT_SOURCE_ID"]], by_id[link["SPOT_TARGET_ID"]]
        seconds = max(1e-5, (int(b["FRAME"]) - int(a["FRAME"])) * dt_s)
        speed = round((b["geodesic_soma_dist_um"] - a["geodesic_soma_dist_um"]) / seconds, 4)
        if math.isnan(speed):
            state = "OUTSIDE_CELL"
        elif abs(speed) <= MOVING_UM_PER_S:
            state = "STATIONARY_DOCKED"
        else:
            state = "ANTEROGRADE_DISTAL" if speed > 0 else "RETROGRADE_PROXIMAL"
        b.update(signed_geodesic_velocity_um_s=speed, transport_state=state)


def volumes_along_process(labels, cell, distance, voxel_um):
    """Volume of the cell and mean volume of the mitochondria in every step away from the cell body."""
    steps = max(1, math.ceil((float(distance.max()) or 1.0) / STEP_UM))
    step_of = np.minimum((distance / STEP_UM).astype(int), steps - 1)
    voxel_um3 = voxel_um[2] * voxel_um[1] * voxel_um[0]
    cell_um3 = np.bincount(step_of[cell], minlength=steps) * voxel_um3
    mito_um3 = sum(np.bincount(step_of[(frame > 0) & cell], minlength=steps) for frame in labels) / len(labels) * voxel_um3
    return [{
        "bin_index": n,
        "geodesic_range_um": f"{n * STEP_UM:.1f}-{(n + 1) * STEP_UM:.1f}",
        "bin_center_um": round(n * STEP_UM + STEP_UM / 2, 2),
        "cytoplasm_volume_um3": round(float(cell_um3[n]), 3),
        "mean_mito_volume_um3": round(float(mito_um3[n]), 3),
        "mitochondrial_occupancy_pct": round(float(mito_um3[n]) / max(1e-5, float(cell_um3[n])) * 100, 2) if cell_um3[n] else 0.0,
    } for n in range(steps)]


def summary(spots, objects):
    """Shares over all objects of all frames, tracked or not. Shares of volume leave out objects outside the cell."""
    shapes = [o["morphology_class"] for o in objects.values()]
    volume = np.zeros(len(NAMES))
    for o in objects.values():
        volume[o["compartment_id"]] += o["volume_um3"]
    inside = volume[1:].sum() or 1.0
    return {
        "total_spots_profiled": len(spots),
        "subtype_fractions": {s: round(shapes.count(s) / max(1, len(shapes)), 3) for s in ("punctus", "rod", "network")},
        "compartment_volume_fraction": {name: round(float(v / inside), 3) for name, v in zip(NAMES[1:], volume[1:])},
    }


def write_centre_line(path, movie, cell, body, distance, voxel_um):
    """
    One point per piece of every 1 um step away from the cell body, joined to the nearest point closer to the body.
    SWC format: number, type (1 = body, 3 = process), x, y, z, radius, number of the point it is joined to.
    """
    scale = np.array(voxel_um)
    thickness = ndimage.distance_transform_edt(cell, sampling=voxel_um)
    if body.any():
        z, y, x = np.argwhere(body).mean(axis=0) * scale
        points = [(round(float(x), 3), round(float(y), 3), round(float(z), 3), round(float(thickness[body].max()), 3), -1)]
    else:
        points = [(0.0, 0.0, 0.0, 1.0, -1)]
    reached = [0.0]                                         # distance from the body at each point

    for step in range(max(1, math.ceil(distance.max() / CENTRE_LINE_STEP_UM))):
        near, far = step * CENTRE_LINE_STEP_UM, (step + 1) * CENTRE_LINE_STEP_UM
        pieces, _ = ndimage.label((distance > near) & (distance <= far) & cell)
        for number, box in enumerate(ndimage.find_objects(pieces), start=1):
            piece = pieces[box] == number
            z, y, x = (np.argwhere(piece).mean(axis=0) + [s.start for s in box]) * scale
            closer = [i for i, d in enumerate(reached) if d <= near]
            parent = min(closer, key=lambda i: math.dist((x, y, z), points[i][:3]))
            points.append((round(float(x), 3), round(float(y), 3), round(float(z), 3),
                           round(max(0.25, float(thickness[box][piece].max())), 3), parent + 1))
            reached.append(far)

    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# SNT & MitoLandscape 3D Arbor Reconstruction for {movie}\n# id type x_um y_um z_um radius_um parent_id\n")
        for number, (x, y, z, radius, parent) in enumerate(points, start=1):
            f.write(f"{number} {1 if number == 1 else 3} {x} {y} {z} {radius} {parent}\n")


def read_table(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_table(path, rows):
    """Without rows there are no columns to name, so the file is empty."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        if rows:
            table = csv.DictWriter(f, list(rows[0]))
            table.writeheader()
            table.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
