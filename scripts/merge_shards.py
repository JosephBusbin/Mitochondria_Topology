#!/usr/bin/env python3
"""
Puts together the lists that the tasks of a scan or extraction wrote (collect_recordings.py --shard K/N).
The result is the same as if one task had done everything.

  python scripts/merge_shards.py PARTS OUT --expected-shards N [--raw-root FOLDER]

Exit code 2: the same file or recording is in two parts, so nothing is written.
Exit code 3: parts are missing because a task failed. The rest is still written, to look at.
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from classify_construct import write_reports
from collect_recordings import count, write_lists


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", type=Path, help="folder with the lists of all tasks")
    parser.add_argument("out", type=Path)
    parser.add_argument("--expected-shards", type=int, required=True, help="how many tasks there were")
    parser.add_argument("--raw-root", default="", help="folder to write in front of each line of movie_list.txt")
    args = parser.parse_args()

    records = {part: json.loads(path.read_text(encoding="utf-8")) for part, path in part_files(args.parts, "extraction_provenance", "json")}
    inventory, health, labels = (read_tables(args.parts, name) for name in ("sld_4d_inventory", "sld_health_audit", "mito_classification"))
    twice = (repeated((r["sld_path"], r["series_index"]) for r in inventory) + repeated(r["extracted_ometiff_relpath"] for r in inventory)
             + repeated(r["rel_path"] for r in health) + repeated(r["rel_path"] for r in labels))
    if twice:
        print(f"[ERROR] in more than one part: {', '.join(str(t) for t in twice[:5])}", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    write_lists(args.out, inventory, health, args.raw_root)
    if labels:
        write_reports(sorted(labels, key=lambda r: PurePosixPath(r["rel_path"]).parts), args.out)
    checksums = sorted((line for _, path in part_files(args.parts, "extracted_checksums", "sha256") for line in path.read_text(encoding="utf-8").splitlines()),
                       key=lambda line: line.split("  ", 1)[1])
    if checksums:
        (args.out / "extracted_checksums.sha256").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    missing = sorted(set(range(1, args.expected_shards + 1)) - set(records))
    first = next(iter(records.values()), {})
    (args.out / "extraction_provenance.json").write_text(json.dumps({
        **first, "timestamp_iso": datetime.now(timezone.utc).isoformat(), "shard": None, "raw_root": args.raw_root,
        "parts": sorted(records), "missing_parts": missing, **count(inventory, health)}, indent=2), encoding="utf-8")

    print(f"{len(records)} parts: {len(health)} files, {len(inventory)} recordings -> {args.out}")
    if missing:
        print(f"[ERROR] missing parts: {missing}. Run them again with: submit_run.bash retry", file=sys.stderr)
    return 3 if missing else 0


def part_files(folder, name, ending):
    """[(part, file)] in the order of the parts."""
    found = [(re.fullmatch(rf"{name}_shard(\d+)\.{ending}", path.name), path) for path in folder.glob(f"{name}_shard*.{ending}")]
    return sorted((int(match[1]), path) for match, path in found if match)


def read_tables(folder, name):
    rows = []
    for _, path in part_files(folder, name, "csv"):
        with open(path, newline="", encoding="utf-8") as f:
            rows += csv.DictReader(f)
    return rows


def repeated(values):
    return [value for value, n in Counter(v for v in values if v).items() if n > 1]


if __name__ == "__main__":
    sys.exit(main())
