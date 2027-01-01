#!/usr/bin/env python3
"""
Stage 3: prepare a recording for finding mitochondria.

  1. Read it, and work out which channel shows the mitochondria.
  2. Undo the drift of the sample (align_frames.py).
  3. Find the cell and cut the recording to it (cell_mask.py).
  4. Check that the mitochondria are brighter than the noise. If not, the job stops after this stage.
  5. Remove haze, and blank everything outside the cell.
  6. Correct for light lost in depth and for bleaching over time.
  7. Scale the brightness, so that recordings from different days are comparable.

Writes to the work folder:
  <movie>_mito_norm.tif      the prepared mitochondria channel (T, Z, Y, X)
  <movie>_cell_RFP_reg.tif   the cell channel, only aligned and cut (if there is one)
  <movie>_cell_mask.tif      the cell
  <movie>_drift_shifts.csv   the measured drift, and how much of the cell is inside the image in each frame
  <movie>_provenance.json    sizes, settings and quality checks

  python scripts/stage3_preprocess.py --config pipeline_config.yaml --input MOVIE.ome.tif --work-dir DIR
"""

# ------------------------------------------------------------------ settings you can tune
MITO_CHANNEL = 1            # used when neither the list below nor the extraction says otherwise; first channel = 1
CELL_CHANNEL = 2
RECORDING_CHOICES = "config/cell_mask_choices.csv"  # channels and mask pieces chosen by eye for single recordings
CELL_MASK_FROM = "auto"     # "cell_channel", "mito", or "auto": the cell channel if its mask is one cell, else the mitochondria
SIZES_IF_MISSING = ()       # (dz_um, dy_um, dx_um, dt_s) for files that do not say; empty = stop

MIN_CONTRAST = 10.0         # brightest mitochondria above background, in noise SDs; below this the recording is unusable
HAZE_RADIUS_PX = 15         # light spread wider than this counts as haze; smaller = removes more
GATE_MARGIN_UM = 1.5        # keep this much around the cell mask

DEPTH_LOSS_TRIGGER = 0.30   # correct for depth if the cell loses more than this share of its light
DEPTH_MAX_GAIN = 3.0        # and brighten no slice more than this

DARKEST_PERCENTILE = 1.0    # becomes 0
BRIGHTEST_PERCENTILE = 99.9 # becomes BRIGHTEST_VALUE
BRIGHTEST_VALUE = 50000

WARN_LOW_SNR = 2.5          # warn if brightest / median is lower
WARN_DRIFT_UM = 15.0        # warn if the sample drifts further
WARN_IN_VIEW = 0.9          # warn if less of the cell than this is inside the image in any frame
FULL_LENGTH_FRAMES = 10     # shorter recordings are marked "short"
# ---------------------------------------------------------------------------------------

import argparse
import csv
import fnmatch
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

import align_frames
import cell_mask
from settings import load_config, use_settings
from tiff_io import read_tiff, write_tiff

EXIT_NO_SIGNAL = 3          # the job script then skips the later stages
NOISE_RING_UM = (3.0, 8.0)  # background and noise are measured this far outside the cell


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()

    used = use_settings(load_config(args.config), sys.modules[__name__], align_frames, cell_mask)
    record = preprocess(args.input, args.work_dir)
    record["settings"] = used
    movie = record["movie_id"]
    (args.work_dir / f"{movie}_provenance.json").write_text(json.dumps(record, indent=2))

    status = record["stage3_preprocessing_metrics"]["qc_status"]
    print(f"[{movie}] Stage 3 done: {status}")
    if status == "FAIL_NO_SIGNAL":
        print(f"[QC FAIL] {movie}: the mitochondria do not stand out from the noise", file=sys.stderr)
        return EXIT_NO_SIGNAL
    return 0


def preprocess(path, work_dir):
    """All steps for one recording. Returns the record for the provenance file."""
    work_dir.mkdir(parents=True, exist_ok=True)
    movie = path.name.removesuffix(".tif").removesuffix(".ome")
    save = lambda ending, image, size=None, **how: write_tiff(work_dir / f"{movie}_{ending}.tif", image, size, **how)

    raw, info = read_tiff(path, axes="TCZYX")
    size = sizes(info, movie)
    voxel_um = (size["dz_um"], size["dy_um"], size["dx_um"])
    channels = choose_channels(path, movie, raw.shape[1])
    mito = raw[:, channels["channel_mito"] - 1].astype(np.float32)
    cell = raw[:, channels["channel_cell"] - 1].astype(np.float32) if channels["channel_cell"] else None
    del raw                                                 # these stacks are large: free what is no longer needed

    drift = align_frames.find_drift(mito if cell is None else cell)
    for stack in (mito, cell):
        if stack is not None:
            align_frames.undo_drift(stack, drift)

    mask, pieces, mask_source = find_cell(mito, cell, voxel_um, channels)
    in_view = align_frames.share_in_view(mask, drift)
    total_drift = save_drift(drift, in_view, size, work_dir / f"{movie}_drift_shifts.csv")
    if min(in_view) < WARN_IN_VIEW:
        print(f"[WARN] {movie}: the cell left the image. In frame {np.argmin(in_view)} only {min(in_view):.0%} of it is in view", file=sys.stderr)
    box = cell_mask.crop_box(mask, voxel_um)
    mask = mask[box]
    mito = np.ascontiguousarray(mito[(slice(None), *box)])
    cell = None if cell is None else np.ascontiguousarray(cell[(slice(None), *box)])
    save("cell_mask", mask.astype(np.uint8) * 255, compression="zlib")

    contrast = measure_contrast(mito, mask, voxel_um)
    gate = ndimage.distance_transform_edt(~mask, sampling=voxel_um) <= GATE_MARGIN_UM
    remove_haze(mito)
    mito *= gate
    # Only a filled cell shows how light is lost in depth; mitochondria may simply be absent there
    depth_loss, corrected = correct_depth(mito, cell if mask_source["source_used"] == "cell_channel" else None, mask)
    for t in range(1, len(mito)):
        mito[t] = match_brightness(mito[t], mito[0])
    dark, bright, snr = scale_brightness(mito)
    mito *= gate

    save("mito_norm", mito.astype(np.uint16), size)
    if cell is not None:
        save("cell_RFP_reg", np.clip(cell, 0, 65535).astype(np.uint16), size)

    if contrast["contrast_sigma"] < MIN_CONTRAST:
        status = "FAIL_NO_SIGNAL"
    else:
        status = "PASS" if snr >= WARN_LOW_SNR and total_drift <= WARN_DRIFT_UM and min(in_view) >= WARN_IN_VIEW else "QC_WARNING"
    return {
        "movie_id": movie,
        "input_path": str(path),
        "calibration": size,
        "channel_mapping": channels,
        "cell_field": pieces,
        "cell_mask": mask_source,
        "analysis_tier": "full" if len(mito) >= FULL_LENGTH_FRAMES else "short",
        "stage3_preprocessing_metrics": {
            "crop_origin_xyz_px": [s.start for s in reversed(box)],
            "cropped_dimensions_xyz_px": [s.stop - s.start for s in reversed(box)],
            "max_cumulative_drift_um": round(total_drift, 3),
            "min_mask_in_view": round(min(in_view), 3),
            "z_attenuation_compensated": corrected,
            "z_attenuation_fitted_drop": depth_loss,
            "pre_norm_p1_0": round(dark, 1),
            "pre_norm_p99_9": round(bright, 1),
            "estimated_snr": snr,
            "raw_mito_contrast": contrast,
            "qc_status": status,
        },
    }


def sizes(info, movie):
    """Voxel size in um and time between frames in s."""
    names = {"dx_um": "PhysicalSizeX", "dy_um": "PhysicalSizeY", "dz_um": "PhysicalSizeZ", "dt_s": "TimeIncrement"}
    given = dict(zip(("dz_um", "dy_um", "dx_um", "dt_s"), SIZES_IF_MISSING))
    size = {ours: info[theirs] if info.get(theirs, 0) > 0 else given.get(ours) for ours, theirs in names.items()}      # some files say 0
    missing = [name for name, value in size.items() if value is None]
    if missing:
        sys.exit(f"[ERROR] {movie}: the file does not give {', '.join(missing)}. Set SIZES_IF_MISSING for this run")
    return size


def choose_channels(path, movie, n_channels):
    """
    Which channel shows the mitochondria and which the cell. In this order:
      1. the list RECORDING_CHOICES, filled in by hand
      2. <movie>.channels.json, written at extraction from laser and construct, if it is sure
      3. the settings above
    """
    choice = {"channel_mito": MITO_CHANNEL, "channel_cell": CELL_CHANNEL, "source": "config_fixed", "confidence": ""}
    row = row_for(movie)
    sidecar = path.with_name(f"{movie}.channels.json")
    if row:
        choice = {"channel_mito": int(row["channel_mito"]), "channel_cell": int(row["channel_cell"] or 0) or None,
                  "source": "override_csv", "confidence": "manual",
                  "cell_mask_source": (row.get("cell_mask_source") or "").strip().lower(),
                  "join_pieces": parse_pieces(row.get("join_pieces")), "keep_piece": parse_pieces(row.get("keep_piece"))}
    elif sidecar.exists():
        found = json.loads(sidecar.read_text(encoding="utf-8"))
        choice["confidence"] = found.get("confidence", "")
        if choice["confidence"] in ("agree", "assumed_green") and found.get("channel_mito") and found.get("channel_cell"):
            choice.update(channel_mito=int(found["channel_mito"]), channel_cell=int(found["channel_cell"]), source="sidecar_auto")

    if n_channels == 1:
        choice.update(channel_mito=1, channel_cell=None, source="single_channel")
    if max(choice["channel_mito"], choice["channel_cell"] or 0) > n_channels:
        sys.exit(f"[ERROR] {movie}: channels {choice['channel_mito']} and {choice['channel_cell']} wanted, but the file has {n_channels}")
    print(f"[{movie}] mitochondria: channel {choice['channel_mito']}, cell: channel {choice['channel_cell']} ({choice['source']})")
    return choice


def row_for(movie):
    """The first row of the list whose movie_pattern fits, or None."""
    if not RECORDING_CHOICES:
        return None
    with open(Path(__file__).parents[1] / RECORDING_CHOICES, newline="", encoding="utf-8") as f:
        return next((row for row in csv.DictReader(f) if fnmatch.fnmatch(movie, row["movie_pattern"].strip())), None)


def parse_pieces(text):
    """'1@2088;30@3474' -> {1: 2088.0, 30: 3474.0}: piece number @ its volume in um3."""
    return {int(number): float(um3) for number, um3 in (item.split("@") for item in (text or "").split(";") if item.strip())}


def save_drift(drift, in_view, size, path):
    """Write the table. Returns the largest distance from the first frame in um."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("timepoint,dx_px,dy_px,dz_px,dx_um,dy_um,dz_um,total_drift_um,mask_in_view\n")
        largest = 0.0
        for t, ((z, y, x), share) in enumerate(zip(drift, in_view)):
            um = (x * size["dx_um"], y * size["dy_um"], z * size["dz_um"])
            total = float(np.sqrt(um[0] ** 2 + um[1] ** 2 + um[2] ** 2))
            largest = max(largest, total)
            f.write(f"{t},{x:.3f},{y:.3f},{z:.3f},{um[0]:.3f},{um[1]:.3f},{um[2]:.3f},{total:.3f},{share:.3f}\n")
    return largest


def find_cell(mito, cell, voxel_um, channels):
    """The mask, the report about its pieces, and which channel it came from and why."""
    wanted = channels.get("cell_mask_source") or CELL_MASK_FROM
    chosen = dict(keep=channels.get("keep_piece"), join=channels.get("join_pieces"))
    source = {"source_config": wanted}
    if wanted not in ("auto", "cell_channel", "mito"):
        sys.exit(f"[ERROR] the cell mask can come from 'auto', 'cell_channel' or 'mito', not from {wanted!r}")
    if cell is None and wanted == "cell_channel":
        sys.exit("[ERROR] CELL_MASK_FROM is 'cell_channel', but this recording has only one channel")

    if cell is not None and wanted != "mito":
        mask, pieces = cell_mask.find_cell(cell.mean(axis=0), voxel_um, from_mito=False)
        if wanted == "cell_channel" or not cell_mask.is_broken_up(pieces):
            if chosen["keep"] or chosen["join"]:
                sys.exit("[ERROR] keep_piece and join_pieces need a mask from the mitochondria: set cell_mask_source to mito")
            return mask, pieces, {**source, "source_used": "cell_channel", "reason": "one dominant cell"}
        source["cell_channel_field"] = pieces

    mask, pieces = cell_mask.find_cell(mito.mean(axis=0), voxel_um, from_mito=True, **chosen)
    reason = "no cell channel" if cell is None else "cell channel is broken up" if "cell_channel_field" in source else "chosen"
    return mask, pieces, {**source, "source_used": "mito", "reason": reason}


def measure_contrast(mito, mask, voxel_um):
    """
    How far the brightest mitochondria stand above the background, in noise SDs. Measured before anything is
    removed or scaled, because that would make pure noise look like mitochondria.
    """
    distance = ndimage.distance_transform_edt(~mask, sampling=voxel_um)
    ring = (distance > NOISE_RING_UM[0]) & (distance < NOISE_RING_UM[1])
    if not ring.any():
        ring = ~mask
    if not ring.any() or not mask.any():
        return {"signal_counts": 0.0, "noise_sd": 0.0, "contrast_sigma": 0.0}
    average = ndimage.gaussian_filter(mito.mean(axis=0), (0.5, 1.0, 1.0))
    signal = float(np.percentile(average[mask], 99.9) - np.median(average[ring]))
    noise = float(np.median(mito[:, ring].std(axis=0)) if len(mito) > 1 else mito[0][ring].std())
    return {"signal_counts": round(signal, 2), "noise_sd": round(noise, 3), "contrast_sigma": round(signal / max(noise, 1e-6), 2)}


def remove_haze(mito):
    """
    Remove single noisy pixels and everything wider than HAZE_RADIUS_PX, slice by slice, in place.
    This must happen before the surroundings are blanked: next to a black edge, haze looks like a narrow object and stays.
    """
    width = 2 * max(3, round(HAZE_RADIUS_PX)) + 1
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    for frame in mito:
        for z in range(len(frame)):
            frame[z] = cv2.morphologyEx(cv2.medianBlur(np.ascontiguousarray(frame[z]), 3), cv2.MORPH_TOPHAT, disc)


def correct_depth(mito, cell, mask):
    """
    Brighten deep slices, in place, if the cell gets darker with depth. Returns (share of light lost, corrected or not).
    The loss is read from the cell channel: a slice without mitochondria is dark for another reason.
    """
    if cell is None or len(mask) < 6:
        return None, False
    average = cell.mean(axis=0)
    enough = max(50, int(0.002 * mask[0].size))
    slices, light = [], []
    for z, inside in enumerate(mask):
        if inside.sum() >= enough and (~inside).sum() >= enough:
            above = float(np.median(average[z][inside]) - np.median(average[z][~inside]))
            if above > 0:
                slices.append(z)
                light.append(above)
    if len(slices) < 6:
        return None, False

    slices = np.array(slices, float)
    slope, start = np.polyfit(slices, np.log(light), 1)
    fitted = np.exp(start + slope * slices)
    loss = float(1 - fitted.min() / fitted.max())
    if loss < DEPTH_LOSS_TRIGGER:
        return round(loss, 3), False
    brightest = slices[fitted.argmax()]
    gain = np.clip(np.exp(-slope * (np.arange(len(mask)) - brightest)), 1, DEPTH_MAX_GAIN).astype(np.float32)
    mito *= gain[:, None, None]
    return round(loss, 3), True


def match_brightness(image, reference):
    """Undo bleaching: give the image the same spread of brightness as the reference (histogram matching, Miura 2020)."""
    image, reference = (np.clip(a, 0, 65535).astype(np.uint16) for a in (image, reference))
    counts, wanted = (np.bincount(a.ravel(), minlength=65536) for a in (image, reference))
    rank, wanted_rank = (np.cumsum(c).astype(float) / c.sum() for c in (counts, wanted))
    # Only values that occur in the reference: otherwise the brightest voxels would all become 65535
    values = np.flatnonzero(wanted)
    new_value = np.interp(rank, wanted_rank[values], values.astype(np.float32))
    new_value[0] = 0                                        # blanked voxels stay blank
    return new_value[image]


def scale_brightness(mito):
    """Scale to 0 ... BRIGHTEST_VALUE, in place. Returns the values that became the ends, and brightest / median."""
    filled = mito[mito > 0]
    dark, middle, bright = (np.percentile(filled, (DARKEST_PERCENTILE, 50, BRIGHTEST_PERCENTILE)) if filled.size else (0, 1, 1))
    mito -= float(dark)
    mito /= max(1e-5, float(bright - dark))
    np.clip(mito, 0, 1, out=mito)
    mito *= float(BRIGHTEST_VALUE)
    return float(dark), float(bright), round(float(bright) / max(1.0, float(middle)), 2)


if __name__ == "__main__":
    sys.exit(main())
