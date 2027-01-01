#!/usr/bin/env python3
"""
Is a finished recording still up to date?

Every stage has a fingerprint made from its scripts, its settings, its input and the stage before it. run_pipeline.bash stores
it when a stage has finished, and skips the stage as long as it stays the same. Any change reruns the stage and all later ones.

  python scripts/fingerprints.py --config pipeline_config.yaml --input MOVIE.ome.tif     prints the three fingerprints
  python scripts/fingerprints.py --config pipeline_config.yaml --classifier              prints the path of the classifier

Needs only Python itself.
"""

import argparse
import ast
import csv
import fnmatch
import hashlib
import json
import sys
from pathlib import Path

from settings import code_folders, load_config

SCRIPTS = Path(__file__).resolve().parent
STAGES = {3: ["stage3_preprocess.py"], 4: ["stage4_segment.py"], 5: ["stage5a_track.py", "stage5b_profile.py"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--classifier", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    print(classifier_path(config) if args.classifier else " ".join(stage_fingerprints(config, args.input).values()))
    return 0


def stage_fingerprints(config, movie, scripts=SCRIPTS):
    """{3: ..., 4: ..., 5: ...} for one recording."""
    prints, previous = {}, ""
    for stage in STAGES:
        parts = [previous]
        for name in files_of_stage(stage, scripts):
            parts.append(f"{name} {sha256(find(name, scripts).read_bytes())} {json.dumps((config.get('overrides') or {}).get(name[:-3]), sort_keys=True)}")
        if stage == 3:
            info = movie.stat()                     # size and time are enough: reading gigabytes would take too long
            parts += [f"{movie.resolve()} {info.st_size} {int(info.st_mtime)}", decisions_about(config, movie)]
        if stage == 4:
            parts.append(sha256(classifier_path(config).read_bytes()) if is_classifier(classifier_path(config)) else "none")
        prints[stage] = previous = sha256("\n".join(parts).encode())
    return prints


def files_of_stage(stage, scripts=SCRIPTS):
    """The stage's scripts and everything they import from the pipeline's folders, directly or not."""
    found, to_do = [], list(STAGES[stage])
    while to_do:
        name = to_do.pop()
        if name in found or not find(name, scripts):
            continue
        found.append(name)
        for node in ast.walk(ast.parse(find(name, scripts).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                to_do += [f"{module.name}.py" for module in node.names]
            elif isinstance(node, ast.ImportFrom):
                to_do.append(f"{node.module}.py")
    return sorted(found)


def find(name, scripts=SCRIPTS):
    return next((folder / name for folder in code_folders(scripts) if (folder / name).exists()), None)


def script_setting(config, script, name):
    """A setting from the top of a script, or its override. Read as text, because the script may need packages that are missing here."""
    override = (config.get("overrides") or {}).get(script) or {}
    if name in override:
        return override[name]
    for node in ast.parse((SCRIPTS / f"{script}.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value)
    raise KeyError(f"{script}.py has no setting {name}")


def decisions_about(config, movie):
    """This recording's line in the list of choices made by eye, and its channels file. Other lines do not matter to it."""
    name = movie.name.removesuffix(".tif").removesuffix(".ome")
    found = []
    choices = script_setting(config, "stage3_preprocess", "RECORDING_CHOICES")
    if choices:
        with open(SCRIPTS.parent / choices, newline="", encoding="utf-8") as f:
            found += [json.dumps(row) for row in csv.DictReader(f) if fnmatch.fnmatch(name, row["movie_pattern"].strip())][:1]
    channels = movie.with_name(f"{name}.channels.json")
    if channels.exists():
        found.append(channels.read_text(encoding="utf-8"))
    return "\n".join(found)


def classifier_path(config):
    return Path(config["paths"]["models_dir"]) / script_setting(config, "stage4_segment", "CLASSIFIER")


def is_classifier(path):
    """An ilastik project is an HDF5 file. An interrupted upload is often empty."""
    try:
        with open(path, "rb") as f:
            return f.read(8) == b"\x89HDF\r\n\x1a\n"
    except OSError:
        return False


def sha256(data):
    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    sys.exit(main())
