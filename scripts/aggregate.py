#!/usr/bin/env python3
"""
Put the results of all recordings of a run into common tables.

Reads the run folder made by submit_run.bash (its run_manifest.json lists every recording), and every recording's
output folder. Two optional lists in the run folder, filled in by hand:
  movie_exclusions.csv   movie_id, reason: recordings to leave out, for example copies
  manual_review.csv      verdicts from looking at the pictures (check_pictures.py writes the blank form)

Writes to RUN/results, and a copy to permanent storage:
  qc_dashboard.csv       one line per recording: quality checks, counts, run time, exclusion, verdicts
  failures.csv           recordings that did not finish, and why
  summary.json           how many recordings are complete, by folder, by type and so on
  all_spots.csv, all_spots_profiled.csv, all_tracks.csv, all_edges.csv, all_process_profiles.csv
                         the tables of all complete recordings, one below the other

  python scripts/aggregate.py --run-dir RUN

Needs only Python itself.
"""

# ------------------------------------------------------------------ settings you can tune
NEAR_EDGE_UM = 5.0          # mark a recording if its cell comes closer to the image's edge than this
# ---------------------------------------------------------------------------------------

import argparse
import csv
import datetime
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

from fingerprints import script_setting
from plan_run import ask, ids_of, latest_task_states, Manifest, read_inventory, read_list, SACCT
from settings import load_config, storage_paths

TABLES = {"all_spots.csv": "spots.csv", "all_spots_profiled.csv": "snt_mitolandscape_tracks.csv", "all_tracks.csv": "tracks.csv",
          "all_edges.csv": "edges.csv", "all_process_profiles.csv": "process_0.5um_profile.csv"}
FIRST_COLUMNS = ["movie_id", "cohort", "protocol", "mito_label"]
OLD_EVENT_COLUMNS = {"NUMBER_SPLITS", "NUMBER_MERGES", "fission_count", "fusion_count", "OUT_DEGREE", "IN_DEGREE"}  # only in runs 1-3
VERDICTS = {"segmentation": {"good", "too many", "too few"}, "tracks": {"good", "bad"}, "keep": {"y", "n"}}
REVIEW_COLUMNS = ("review_segmentation", "review_tracks", "review_keep", "review_notes", "main_set")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path, help="default: RUN/results")
    parser.add_argument("--sacct-file", type=Path, help="saved output of sacct, instead of asking Slurm")
    parser.add_argument("--exclusions", type=Path, help="default: RUN/movie_exclusions.csv")
    parser.add_argument("--review-csv", type=Path, help="default: RUN/manual_review.csv")
    parser.add_argument("--no-persist", action="store_true", help="no copy on permanent storage")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    summary = aggregate(run, (args.out_dir or run / "results").resolve(), args.sacct_file.read_text() if args.sacct_file else None,
                        args.exclusions or run / "movie_exclusions.csv", args.review_csv or run / "manual_review.csv", not args.no_persist)
    print(f"{summary['movies_total']} recordings: {summary['movies_complete']} complete, {summary['movies_failed']} failed, "
          f"{summary['movies_excluded']} excluded")
    for reason, count in summary["failure_reasons"].items():
        print(f"  {count:4d} x {reason}")
    return 0


def aggregate(run, out, sacct_text, exclusions_file, review_file, persist):
    manifest = Manifest(run / "run_manifest.json")
    if not manifest.data["jobs"]:
        sys.exit(f"[ERROR] {run}/run_manifest.json lists no jobs")
    paths = storage_paths()
    out.mkdir(parents=True, exist_ok=True)

    movies, job_records = movies_of_run(run, manifest, paths["MITO_RAW_ROOT"], sacct_text)
    inventory = {r["extracted_ometiff_relpath"]: r for r in read_inventory(run / "scan" / "merged" / "sld_4d_inventory.csv")
                 if r.get("extracted_ometiff_relpath")}
    margin_um = crop_margins(run, manifest)
    rows = [dashboard_row(movie, paths, inventory, job_records, margin_um) for movie in movies]
    add_decisions(rows, read_exclusions(exclusions_file), read_review(review_file))

    failures = [{"movie_id": r["movie_id"], "cohort": r["cohort"], "reason": why, "stage3_qc_status": r["stage3_qc_status"],
                 "movie_path": r["movie_path"], "logs": manifest.data.get("log_dir", "")}
                for r in rows if not r["excluded"] and (why := failure_reason(r))]
    failed = {f["movie_id"] for f in failures}
    complete = [r for r in rows if not r["excluded"] and r["movie_id"] not in failed]
    write_table(out / "qc_dashboard.csv", list(rows[0]) if rows else ["movie_id"], rows)
    write_table(out / "failures.csv", ["movie_id", "cohort", "reason", "stage3_qc_status", "movie_path", "logs"], failures)
    lines = {name: join_tables(complete, ending, out / name) for name, ending in TABLES.items()}

    count = lambda key, of: dict(sorted(Counter(r[key] or "unknown" for r in of).items()))
    summary = {
        "generated": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        **{key: manifest.data.get(key) for key in ("run_id", "git_sha", "config_sha256", "model_refit")},
        "movies_total": len(rows), "movies_complete": len(complete), "movies_failed": len(failures),
        "movies_excluded": sum(bool(r["excluded"]) for r in rows),
        "movies_main_set": sum(r.get("main_set") == "y" for r in complete),
        "excluded": {r["movie_id"]: r["excluded"] for r in rows if r["excluded"]},
        "failure_reasons": count("reason", failures),
        "complete_by_cohort": count("cohort", complete),
        "complete_by_protocol": count("protocol", complete),
        "complete_by_tier": count("analysis_tier", complete),
        "complete_by_cell_mask_source": count("cell_mask_source", complete),
        "edge_flags_complete": count("edge_flag", complete),
        "rows_per_table": lines,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.copy2(manifest.path, out / "run_manifest.json")
    if persist:
        copy = Path(paths["MITO_OUTPUT_ROOT"]) / "_runs" / (manifest.data.get("run_id") or run.name)
        copy.mkdir(parents=True, exist_ok=True)
        for file in out.iterdir():
            if file.is_file():
                shutil.copy2(file, copy)
    return summary


# ---------------------------------------------------------------- which recordings, and how their jobs went

def movies_of_run(run, manifest, raw_root, sacct_text):
    """Paths of all recordings, and {(recording as listed, "stage3" or "stage45"): Slurm's record}."""
    jobs = [job for _, job in sorted(manifest.data["jobs"].items())
            if job.get("phase") in ("canary", "stage3", "stage45", "overflow") and job.get("list")]
    if sacct_text is None:
        ids = [i for i in ids_of(manifest.data["jobs"]) if not i.startswith("DRY_")]
        sacct_text = ask([*SACCT, ",".join(ids)]) if ids else ""
        if sacct_text is None:
            print("[WARN] Slurm does not answer: no run times", file=sys.stderr)
            sacct_text = ""

    movies, records = {}, {}
    for job in jobs:
        path = Path(job["list"])
        path = path if path.exists() else run / "lists" / path.name     # the run folder may have been moved
        if not path.exists():
            print(f"[WARN] {path} is missing: its recordings are left out", file=sys.stderr)
            continue
        listed = read_list(path)
        movies.update(dict.fromkeys(os.path.join(raw_root, entry) for entry in listed))     # a full path stays as it is
        stage = "stage45" if job["phase"] == "stage45" or "4" in str(job.get("stages", "")) else "stage3"
        for index, record in latest_task_states(job, sacct_text).items():
            if 1 <= index <= len(listed):
                records[listed[index - 1], stage] = record
    return list(movies), records


def crop_margins(run, manifest):
    """How much Stage 3 left around the cell in this run: (sideways, in depth) in um."""
    config = {}
    for path in (Path(manifest.data.get("config_path") or ""), run / Path(manifest.data.get("config_path") or "").name):
        if path.is_file():
            try:
                config = load_config(path)
            except ValueError:                      # a config from before the settings moved into the scripts
                pass
            break
    return [script_setting(config, "cell_mask", name) for name in ("CROP_MARGIN_XY_UM", "CROP_MARGIN_Z_UM")]


# ---------------------------------------------------------------- one line per recording

def dashboard_row(path, paths, inventory, job_records, margin_um):
    movie, cohort = Path(path).name.removesuffix(".tif").removesuffix(".ome"), Path(path).parent.name
    final, work = (Path(paths[root]) / cohort / movie for root in ("MITO_OUTPUT_ROOT", "MITO_SCRATCH_ROOT"))
    record = read_json(final / f"{movie}_provenance.json") or read_json(work / f"{movie}_provenance.json")
    listed = next((row for name, row in inventory.items() if path == name or path.endswith("/" + name)), {})
    part = lambda key: record.get(key) or {}
    stage3, stage4 = part("stage3_preprocessing_metrics"), part("stage4_segmentation_metrics")
    size = record.get("calibration") or {"dt_s": listed.get("time_interval_s"), "dz_um": listed.get("phys_size_z_um"), "dx_um": listed.get("phys_size_x_um")}
    edge_xy, edge_z = distance_to_edge(stage3, size, listed, final / f"{movie}_drift_shifts.csv", margin_um)
    row = {
        "movie_id": movie, "cohort": cohort, "protocol": protocol(size), "mito_label": listed.get("mito_label", ""), "movie_path": path,
        "estimated_uncompressed_gb": listed.get("estimated_uncompressed_gb", ""), "size_t": listed.get("size_t", ""),
        "analysis_tier": record.get("analysis_tier") or listed.get("analysis_tier", ""),
        "cell_mask_source": part("cell_mask").get("source_used", ""),
        "channel_mito": part("channel_mapping").get("channel_mito", ""),
        "channel_cell": part("channel_mapping").get("channel_cell") or "",
        "channel_mapping_source": part("channel_mapping").get("source", ""),
        "n_cell_components": part("cell_field").get("n_cell_components", ""),
        "stage3_qc_status": stage3.get("qc_status", ""),
        "raw_mito_contrast_sigma": (stage3.get("raw_mito_contrast") or {}).get("contrast_sigma", ""),
        "max_cumulative_drift_um": stage3.get("max_cumulative_drift_um", ""),
        "min_mask_in_view": stage3.get("min_mask_in_view", ""),
        "estimated_snr": stage3.get("estimated_snr", ""),
        "mean_objects_per_frame": stage4.get("mean_instances_per_frame", ""),
        "total_tracks": part("stage5_tracking_summary").get("total_tracks_filtered", ""),
        "edge_margin_xy_um": "" if edge_xy is None else f"{edge_xy:.2f}",
        "edge_margin_z_um": "" if edge_z is None else f"{edge_z:.2f}",
        "edge_flag": edge_flag(edge_xy, edge_z),
        **{f"stage{n}_done": time_finished(work / f"{movie}_stage{n}.done") for n in (3, 4, 5)},
        "final_dir": str(final),
    }
    for stage in ("stage3", "stage45"):
        job = job_records.get((path, stage)) or {}
        row[f"{stage}_state"], row[f"{stage}_exit"] = str(job.get("state", "")), str(job.get("exit", ""))
        row[f"{stage}_elapsed_s"] = f"{float(job['elapsed_s']):.0f}" if job.get("elapsed_s") else ""
        row[f"{stage}_maxrss_gb"] = f"{float(job['maxrss_mb']) / 1024:.2f}" if job.get("maxrss_mb") else ""
    return row


def protocol(size):
    """Recordings made with the same settings get the same text, such as dt15.4_dz1.00_dxy0.184."""
    return "_".join(f"{name}{float(size[key]):.{digits}f}" for name, key, digits in (("dt", "dt_s", 1), ("dz", "dz_um", 2), ("dxy", "dx_um", 3))
                    if size.get(key) not in (None, ""))


def distance_to_edge(stage3, size, listed, drift_file, margin_um):
    """
    How close the cell comes to the edge of the image in any frame, in um: (sideways, in depth). Negative = partly out of view.
    Uses the box around the cell, so a slanted cell is really farther away. (None, None) if something is not known.
    """
    try:
        starts, lengths = stage3["crop_origin_xyz_px"], stage3["cropped_dimensions_xyz_px"]
        image = [int(listed[f"size_{axis}"]) for axis in "xyz"]
        um = [float(size[f"d{axis}_um"]) for axis in "xyz"]
        with open(drift_file, newline="", encoding="utf-8") as f:
            drift = [[float(row[f"d{axis}_px"]) for axis in "xyz"] for row in csv.DictReader(f)]
    except (KeyError, ValueError, OSError):
        return None, None
    if not drift:
        return None, None
    nearest = []
    for axis in range(3):
        margin = max((2, 2, 1)[axis], round(margin_um[axis == 2] / um[axis]))
        end = starts[axis] + lengths[axis]
        # Where the box was cut at the edge of the image, the cell is taken to reach the edge
        first = starts[axis] + margin if starts[axis] > 0 else 0
        last = end - margin if end < image[axis] else image[axis]
        # Drift is what was added to bring a frame back, so the cell really was at its place minus the drift
        nearest.append(min(min(first - d[axis], image[axis] - (last - d[axis])) for d in drift) * um[axis])
    return round(min(nearest[:2]), 2), round(nearest[2], 2)


def edge_flag(xy_um, z_um):
    if xy_um is None:
        return ""
    flags = ["LEAVES_FRAME_XY"] if xy_um < 0 else ["NEAR_EDGE_XY"] if xy_um < NEAR_EDGE_UM else []
    return ";".join(flags + ["AT_Z_END"] * (z_um <= 0)) or "OK"


def failure_reason(row):
    """None if the recording is complete, else why not."""
    if row["stage5_done"] and Path(row["final_dir"], f"{row['movie_id']}_tracks.csv").exists():
        return None
    if row["stage3_qc_status"].startswith("FAIL") or "3" in (row["stage3_exit"], row["stage45_exit"]):
        return f"QC_FAIL ({row['stage3_qc_status'] or 'exit 3'}; contrast {row['raw_mito_contrast_sigma'] or '?'} sigma)"
    if row["stage45_exit"] == "5":
        return "STAGE4_IMPLAUSIBLE_FOREGROUND (foreground covers most of the cell; train ilastik again, exit 5)"
    for stage in ("stage45", "stage3"):
        if row[f"{stage}_state"] not in ("", "COMPLETED"):
            return f"{stage.upper()}_{row[f'{stage}_state']} (exit {row[f'{stage}_exit']})"
    if not row["stage3_done"]:
        return "STAGE3_NOT_DONE"
    return "STAGE4_NOT_DONE" if not row["stage4_done"] else "STAGE5_NOT_DONE_OR_OUTPUT_MISSING"


# ---------------------------------------------------------------- decisions made by hand

def add_decisions(rows, exclusions, review):
    """An excluded recording stays in the dashboard, but not in the tables. main_set = kept, with both verdicts good.
    describe_run.py puts the column main_set of the conditions table before it."""
    known = {r["movie_id"] for r in rows}
    for what, names in (("exclusions", set(exclusions) - known), ("review", set(review) - known)):
        if names:
            print(f"[WARN] {what}: not in this run: {', '.join(sorted(names))}", file=sys.stderr)
    for row in rows:
        row["excluded"] = exclusions.get(row["movie_id"], "")
        if review:
            row.update(review.get(row["movie_id"], dict.fromkeys(REVIEW_COLUMNS, "")))
            if row["excluded"] and row["main_set"]:
                row["main_set"] = "n"


def read_exclusions(path):
    if not path.exists():
        return {}
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.lstrip().startswith("#")]
    return {r["movie_id"].strip(): (r.get("reason") or "excluded").strip() for r in csv.DictReader(lines) if (r["movie_id"] or "").strip()}


def read_review(path):
    """Filled in by hand, so spaces, capitals, missing last columns and commas in the notes are fine. A verdict that is not in VERDICTS is not."""
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        header, *rows = [[cell.strip() for cell in row] for row in csv.reader(f) if any(cell.strip() for cell in row)]
    place = {name: next(i for i, h in enumerate(header) if h.lower().startswith(name)) for name in ("movie_id", *VERDICTS, "notes")}
    review = {}
    for row in rows:
        row += [""] * (len(header) - len(row))
        movie = row[place["movie_id"]]
        verdict = {name: row[place[name]].lower() for name in VERDICTS}
        wrong = {name: v for name, v in verdict.items() if v not in VERDICTS[name]}
        if wrong or movie in review:
            sys.exit(f"[ERROR] {path}: {movie}: {f'unexpected verdict {wrong}' if wrong else 'listed twice'}")
        review[movie] = {**{f"review_{name}": v for name, v in verdict.items()},
                         "review_notes": ", ".join(cell for cell in row[place["notes"]:] if cell),
                         "main_set": "y" if verdict == {"segmentation": "good", "tracks": "good", "keep": "y"} else "n"}
    return review


# ---------------------------------------------------------------- files

def join_tables(rows, ending, out):
    """All recordings' tables of one kind, one below the other. Returns the number of lines."""
    sources = [(r, path) for r in rows if (path := Path(r["final_dir"]) / f"{r['movie_id']}_{ending}").exists()]
    columns = list(FIRST_COLUMNS)
    for _, path in sources:
        with open(path, newline="", encoding="utf-8") as f:
            columns += [c for c in next(csv.reader(f), []) if c not in columns and c not in OLD_EVENT_COLUMNS]
    count = 0
    with open(out, "w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, columns, extrasaction="ignore")
        table.writeheader()
        for row, path in sources:
            first = {c: row[c] for c in FIRST_COLUMNS}
            with open(path, newline="", encoding="utf-8") as source:
                for line in csv.DictReader(source):
                    table.writerow({**line, **first})
                    count += 1
    return count


def write_table(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, columns)
        table.writeheader()
        table.writerows(rows)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def time_finished(marker):
    """When a stage finished, from its .done file; empty if it did not."""
    try:
        return next((line.split("=", 1)[1] for line in marker.read_text().splitlines() if line.startswith("completed=")), "")
    except OSError:
        return ""


if __name__ == "__main__":
    sys.exit(main())
