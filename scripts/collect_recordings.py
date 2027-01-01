#!/usr/bin/env python3
"""
Finds the 3D time-lapse recordings in SlideBook files and extracts them as OME-TIFF images.

  1. Find all .sld and .sldy files, and leave out locked, empty and unfinished ones
  2. Optional: decide from the names which files show mitochondria (classify_construct.py)
  3. List the recordings inside each file, without loading images (slidebook.py)
  4. Mark the recordings with enough slices, frames and channels
  5. With --extract: write each marked recording as an image, with a small file that tells which channel is which

  python scripts/collect_recordings.py SOURCE OUT [--extract] [--plasmid-csv TABLE.csv [--only-mito]]

Writes: sld_4d_inventory.csv (all recordings), sld_health_audit.csv (all files, and why some cannot be read), movie_list.txt (marked
recordings), extraction_provenance.json, with a plasmid table the two lists of classify_construct.py, and with --extract
extracted_checksums.sha256. Images that are already there are not extracted again.

On SciClone, submit_run.bash gives each task a part of the files (--shard K/N), and merge_shards.py puts the lists together.
Needs only Python itself, and also runs on Windows.
"""

import argparse
import csv
import json
import os
import platform
import re
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from xml.etree.ElementTree import ParseError

import classify_construct
import slidebook
from settings import load_config, use_settings

# A recording is extracted if it has at least
MIN_SLICES = 15
MIN_FRAMES = 10             # shorter ones are too short for rates of change ...
MIN_FRAMES_SHORT = 4        # ... but from this length on they are still taken, marked "short", if they are real time-lapses. 0 = never
MIN_CHANNELS = 1            # 2 = only recordings that also show the cell

# Files that are not worth opening
SMALLEST_FILE_KB = 64       # anything smaller is an unfinished file
EMPTY_SLIDE_KB = 1000       # an unreadable file below this size holds only SlideBook's settings and no images (about 200 KB)
TEMPORARY = ("~", ".~", "._", ".#", "temp")     # names of locked or temporary files begin like this. They are never opened

FILE_TYPES = (".sld", ".sldy")
READABLE = ("OK_4D", "OK_NON_4D")
INVENTORY_COLUMNS = (
    "cohort_year", "sld_path", "sld_filename", "sld_file_size_gb", "series_index", "series_name", "size_x", "size_y", "size_z", "size_c", "size_t",
    "pixel_type", "bits_per_pixel", "phys_size_x_um", "phys_size_y_um", "phys_size_z_um", "time_interval_s", "estimated_uncompressed_gb",
    "is_4d_timelapse", "calibration_complete", "extracted_ometiff_relpath", "mito_label", "mito_fp", "mito_color", "red_mito_flag", "channel_names",
    "channel_emission_nm", "channel_excitation_nm", "channel_colors", "channel_roles_guess", "channel_assignment_confidence", "analysis_tier")
HEALTH_COLUMNS = ("cohort_year", "rel_path", "sld_filename", "file_size_mb", "modified_utc", "has_companion_dirs", "magic_hex", "is_null_header",
                  "status", "total_series", "qualifying_4d_series", "error_summary")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="folder with the SlideBook files; nothing in it is changed")
    parser.add_argument("out", type=Path, help="folder for the images")
    parser.add_argument("--extract", action="store_true", help="write the images; otherwise only the lists")
    parser.add_argument("--config", type=Path, help="pipeline_config.yaml, for its overrides")
    parser.add_argument("--file-list", type=Path, help="only these files, one per line, instead of the whole folder")
    parser.add_argument("--shard", help="K/N: only every Nth file, beginning with the Kth")
    parser.add_argument("--report-dir", type=Path, help="folder for the lists (default: OUT)")
    parser.add_argument("--raw-root", default="", help="folder to write in front of each line of movie_list.txt")
    parser.add_argument("--plasmid-csv", type=Path, help="the lab's plasmid table, to label the files by name")
    parser.add_argument("--mito-overrides", type=Path, help="corrections of the labels: a CSV with pattern,label,note")
    parser.add_argument("--only-mito", action="store_true", help="leave out files that are not labelled MITO")
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    reports = (args.report_dir or out).resolve()
    if not source.is_dir():
        raise SystemExit(f"[ERROR] folder not found: {source}")
    if source == out:
        raise SystemExit("[ERROR] the images must not be written into the folder with the SlideBook files")
    used = use_settings(load_config(args.config) if args.config else {}, sys.modules[__name__], slidebook)
    part, parts = read_shard(args.shard)
    suffix = f"_shard{part}" if args.shard else ""

    files = (files_from_list(args.file_list, source) if args.file_list else
             sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in FILE_TYPES))[part - 1::parts]
    print(f"{len(files)} SlideBook files" + (f" (part {part} of {parts})" if args.shard else ""))
    labels = label_files(files, source, args)

    inventory, health = [], []
    with tempfile.TemporaryDirectory(prefix="mito_bf_") as work_dir:
        programs = slidebook.BioFormats(work_dir)
        for path in files:
            recordings, about = inspect_file(path, source, programs, labels.get(path), args.only_mito)
            inventory += recordings
            health.append(about)
            if about["status"] not in READABLE:
                print(f"  left out: {path.name} [{about['status']}] {about['error_summary'][:150]}")
        reports.mkdir(parents=True, exist_ok=True)
        write_lists(reports, inventory, health, args.raw_root, suffix)
        if labels:
            classify_construct.write_reports([call.row() for call in labels.values()], reports, suffix)
        provenance = {
            "timestamp_iso": datetime.now(timezone.utc).isoformat(), "host_os": platform.platform(), "python_version": platform.python_version(),
            "bioformats_version": programs.version, "slidebook_reader": programs.reader, "source_dir": str(source), "output_dir": str(out),
            "extract": args.extract, "settings": used, "shard": args.shard, "file_list": str(args.file_list or ""), "raw_root": args.raw_root,
            "plasmid_csv": str(args.plasmid_csv or ""), "mito_overrides": str(args.mito_overrides or ""), "only_mito": args.only_mito,
            **count(inventory, health)}
        (reports / f"extraction_provenance{suffix}.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        print(f"{len(inventory)} recordings, {provenance['recordings_to_extract']} of them to extract. Lists: {reports}")
        return extract(inventory, out, programs, reports / f"extracted_checksums{suffix}.sha256") if args.extract else 0


# ---------------------------------------------------------------- finding files

def files_from_list(path, source):
    files = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip() and not line.startswith("#"):
            file = (source / line.strip()).resolve()        # a full path stays as it is
            if source not in file.parents:
                raise SystemExit(f"[ERROR] {path}: {line.strip()} is not in {source}")
            files.append(file)
    return sorted(f for f in set(files) if f.suffix.lower() in FILE_TYPES)


def read_shard(text):
    """'3/20' -> (3, 20). Without it, everything is one part."""
    match = re.fullmatch(r"(\d+)/(\d+)", text or "1/1")
    if not match or not 1 <= int(match[1]) <= int(match[2]):
        raise SystemExit(f"[ERROR] --shard must be K/N with K from 1 to N, not '{text}'")
    return int(match[1]), int(match[2])


def label_files(files, source, args):
    """{file: what its name says}, or nothing without a plasmid table."""
    if not args.plasmid_csv:
        return {}
    try:
        words = classify_construct.load_lexicon()
        table = classify_construct.load_construct_table(args.plasmid_csv, words)
        overrides = classify_construct.load_overrides(args.mito_overrides)
    except classify_construct.InputError as error:
        raise SystemExit(f"[ERROR] {error}")
    labels = {f: classify_construct.classify_name(f.relative_to(source).as_posix(), table, words, overrides) for f in files if not not_worth_opening(f)[0]}
    print("labels: " + ", ".join(f"{label} {n}" for label, n in Counter(c.label for c in labels.values()).items()))
    return labels


def not_worth_opening(path):
    """(status, reason), or ("", "")"""
    if path.name.startswith(TEMPORARY):
        return "SKIPPED_TEMP_OR_LOCK", "locked, temporary or hidden file"
    try:
        size = path.stat().st_size
    except OSError as error:
        return "UNREADABLE_FILE", str(error)
    if size < SMALLEST_FILE_KB * 1024:
        return "SKIPPED_STUB", f"unfinished file: {size} bytes"
    return "", ""


# ---------------------------------------------------------------- looking into a file

def inspect_file(path, source, programs, label, only_mito):
    """(its recordings, a line for the health table)"""
    recordings, (status, error) = [], not_worth_opening(path)
    start = b""
    if not status and only_mito and label and label.label != "MITO":
        status, error = "SKIPPED_NOT_MITO", f"{label.label}: {label.reasons}"
    elif status in ("", "SKIPPED_STUB"):
        with open(path, "rb") as f:
            start = f.read(4096)
    if not status and not any(start):
        status, error = "EMPTY_OR_NULL_FILE", "the file begins with zeros only: the recording was interrupted"
    if not status:
        try:
            recordings = [describe(r, path, source, label) for r in programs.list_recordings(path)]
            status = "OK_4D" if any(r["is_4d_timelapse"] for r in recordings) else "OK_NON_4D" if recordings else "EMPTY_NO_IMAGES"
        except slidebook.Unreadable as problem:
            status, error = why_unreadable(str(problem), path.stat().st_size)
        except (ParseError, ValueError, OSError) as problem:
            status, error = "OME_XML_PARSE_ERR", f"{type(problem).__name__}: {problem}"[:300]
    exists = path.exists()
    return recordings, {
        "cohort_year": cohort_year(path), "rel_path": path.relative_to(source).as_posix(), "sld_filename": path.name,
        "file_size_mb": round(path.stat().st_size / 1024 ** 2, 3) if exists else 0.0,
        "modified_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if exists else "",
        # SlideBook 6 and later may keep the images in a folder next to the file
        "has_companion_dirs": any((path.parent / f"{path.stem}{end}").is_dir() for end in ("_data", ".sld_Files", "_Files", ".dir")),
        "magic_hex": start[:16].hex(), "is_null_header": exists and status in ("EMPTY_OR_NULL_FILE", "SKIPPED_STUB") and not any(start),
        "status": status, "total_series": len(recordings), "qualifying_4d_series": sum(r["is_4d_timelapse"] for r in recordings), "error_summary": error}


def describe(recording, path, source, label):
    """Adds to a recording what depends on its file, on the limits above and on the label."""
    enough = recording["size_z"] >= MIN_SLICES and recording["size_c"] >= MIN_CHANNELS
    # Series of single stacks look like short time-lapses, but have no time step
    short = MIN_FRAMES_SHORT > 0 and recording["size_t"] >= MIN_FRAMES_SHORT and (recording["time_interval_s"] or 0) > 0
    tier = "" if not enough else "full" if recording["size_t"] >= MIN_FRAMES else "short" if short else ""
    folder = path.parent.relative_to(source)
    if folder == Path("."):
        folder = Path(cohort_year(path))
    image = f"{path.stem}__S{recording['series_index']:02d}_{plain_name(recording['series_name'])}.ome.tif"
    color = label.mito_color if label else ""
    roles, confidence = slidebook.guess_channels(recording["channel_colors"].split("|"), color)
    return {
        **recording, "cohort_year": cohort_year(path), "sld_path": str(path), "sld_filename": path.name,
        "sld_file_size_gb": round(path.stat().st_size / 1024 ** 3, 4), "is_4d_timelapse": bool(tier), "analysis_tier": tier,
        "extracted_ometiff_relpath": (folder / image).as_posix() if tier else "",
        "mito_label": label.label if label else "", "mito_fp": label.mito_fp if label else "", "mito_color": color,
        "red_mito_flag": bool(label and label.red_mito_flag), "channel_roles_guess": roles, "channel_assignment_confidence": confidence}


def why_unreadable(message, size):
    """(status, message on one line). The manual for the lab PC explains each status."""
    message = " | ".join(line.strip() for line in message.splitlines() if line.strip())
    for status, signs in (
            ("SLIDEBOOK_IMAGE_RECORDS_ERR", ("not a valid slidebook document", "problem reading the image records")),
            ("MISSING_SB6_READER", ("arrayindexoutofboundsexception", "slidebookreader")),      # the reader inside Bio-Formats, not the one by 3i
            ("JNI_OR_JAVA_ERR", ("unsatisfiedlinkerror", "noclassdeffounderror", "outofmemoryerror")),
            ("SLIDEBOOK_SESSION_CONCURRENCY_ERR", ("file already open", "file not open"))):
        if any(sign in message.lower() for sign in signs):
            return status, message[:300]
    if size < EMPTY_SLIDE_KB * 1000:
        return "EMPTY_SLIDE_HEADER_ONLY", f"{size} bytes: only SlideBook's settings, no images. {message}"[:300]
    return "OTHER_ERR", message[:300]


def cohort_year(path):
    """From the name of the file or, if it has none, from the nearest folder with a year in its name."""
    for part in reversed(path.parts):
        if match := re.search(r"(?<!\d)20[12]\d(?!\d)", part):
            return match[0]
    match = re.search(r"20[12]\d", path.stem)
    return match[0] if match else "unclassified"


def plain_name(text):
    """Only letters, digits, dots and hyphens, joined by single underscores."""
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())).strip("_") or "series"


# ---------------------------------------------------------------- writing

def write_lists(folder, inventory, health, raw_root="", suffix=""):
    """Also used by merge_shards.py, so that a run in parts ends with the same files."""
    inventory.sort(key=lambda r: (r["sld_path"], int(r["series_index"])))
    health.sort(key=lambda r: (r["cohort_year"], r["rel_path"]))
    for name, columns, rows in (("sld_4d_inventory", INVENTORY_COLUMNS, inventory), ("sld_health_audit", HEALTH_COLUMNS, health)):
        with open(folder / f"{name}{suffix}.csv", "w", newline="", encoding="utf-8") as f:
            table = csv.DictWriter(f, columns)
            table.writeheader()
            table.writerows(rows)
    root = raw_root.rstrip("/") + "/" if raw_root else ""
    lines = [f"{root}{r['extracted_ometiff_relpath']}\n" for r in inventory if r["extracted_ometiff_relpath"]]
    (folder / f"movie_list{suffix}.txt").write_text("".join(lines), encoding="utf-8")


def count(inventory, health):
    return {"files_by_status": dict(Counter(r["status"] for r in health)), "recordings": len(inventory),
            "recordings_to_extract": sum(1 for r in inventory if r["extracted_ometiff_relpath"])}


def extract(inventory, out, programs, checksum_file):
    checksums, failed = {}, 0
    for recording in inventory:
        name = recording["extracted_ometiff_relpath"]
        if not name:
            continue
        image = out / name
        image.parent.mkdir(parents=True, exist_ok=True)
        slidebook.write_channel_file(recording, image)
        there = image.exists()
        error = "" if there else programs.extract(recording["sld_path"], recording["series_index"], image)
        if error:
            print(f"  FAILED {name}: {error}", file=sys.stderr)
            failed += 1
            continue
        checksums[name] = slidebook.sha256(image)
        print(f"  {'already there' if there else 'extracted'}: {name} ({os.path.getsize(image) / 1024 ** 3:.2f} GB)")
    checksum_file.write_text("".join(f"{checksum}  {name}\n" for name, checksum in sorted(checksums.items())), encoding="utf-8")
    print(f"{len(checksums)} images in {out}" + (f", {failed} FAILED" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
