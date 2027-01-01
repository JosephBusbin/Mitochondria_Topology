#!/usr/bin/env python3
"""
Cuts single frames out of Stage 3 images, to mark mitochondria in them with ilastik (docs/manuals/ilastik_training_protocol.md).

  python scripts/make_training_sample.py --out DIR WORK/*/MOVIE_mito_norm.tif ...

Stage 3 images are in the work folder of a run. If they are gone: submit_run.bash or run_pipeline.bash --stages 3 makes them again.
Writes MOVIE_mito_norm_t0-7-14.tif for each recording, and training_manifest.csv with frames, sizes and checksums. Run it on a compute node.
"""

import argparse
import csv
import hashlib
from pathlib import Path

from tiff_io import read_tiff, write_tiff

FRAMES = (0.0, 0.5, 1.0)        # which frames to take: 0 = first, 1 = last. Early and late frames differ because the dye fades


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in args.images:
        images, info = read_tiff(path, axes="TZYX")
        frames = sorted({int(share * (len(images) - 1) + 0.5) for share in FRAMES})
        target = args.out / f"{path.name.removesuffix('.tif')}_t{'-'.join(str(t) for t in frames)}.tif"
        write_tiff(target, images[frames], info, axes="TZYX")
        rows.append({"training_stack": target.name, "source": str(path), "frames": ";".join(str(t) for t in frames), "n_t_movie": len(images),
                     "shape_tzyx": "x".join(str(n) for n in images[frames].shape), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
        print(f"{target.name}: {rows[-1]['shape_tzyx']}")
    with open(args.out / "training_manifest.csv", "w", newline="") as f:
        table = csv.DictWriter(f, rows[0])
        table.writeheader()
        table.writerows(rows)


if __name__ == "__main__":
    main()
