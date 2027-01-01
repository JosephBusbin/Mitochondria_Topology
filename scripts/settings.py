#!/usr/bin/env python3
"""
Storage paths and settings, shared by all scripts.

Every script has its settings at its top. pipeline_config.yaml holds the paths, the Slurm resources and,
if wanted, other values for one run:

    overrides:
      stage4_segment:                 # the script's name
        FOREGROUND_PROBABILITY: 0.6   # the setting's name, as at the top of that script
"""

import os
import re
from pathlib import Path

# Used when a path is not set in the environment. The same list is in mito_env.bash, and a test compares the two.
STORAGE = {
    "MITO_DATA_ROOT": "/sciclone/data10/{USER}/mito_pipeline",
    "MITO_RAW_ROOT": "{MITO_DATA_ROOT}/raw_ometiff",
    "MITO_MODELS_DIR": "{MITO_DATA_ROOT}/models",
    "MITO_OUTPUT_ROOT": "{MITO_DATA_ROOT}/outputs",
    "MITO_TOOLS_DIR": "{MITO_DATA_ROOT}/tools",
    "MITO_SCRATCH_ROOT": "/sciclone/scr30/{USER}/mito_work",
    "MITO_ILASTIK_BIN": "{MITO_TOOLS_DIR}/ilastik/run_ilastik.sh",
}
TAKE_OVERRIDES = ("collect_recordings", "slidebook", "stage3_preprocess", "align_frames", "cell_mask", "stage4_segment", "split_touching",
                  "s2", "outlines", "recording", "s2_recording", "stage5a_track", "stage5b_profile")
MOVED_TO_SCRIPTS = ("metadata_defaults", "stage3_preprocessing", "stage4_hybrid_segmentation",
                    "stage5_tracking_and_mitolandscape")  # sections of older configs


def storage_paths():
    """All storage paths: from the environment, or else from the list above."""
    paths = {"USER": os.environ.get("USER") or Path.home().name}
    for name, default in STORAGE.items():
        paths[name] = os.environ.get(name) or default.format(**paths)
    return paths


def load_config(path):
    """Read pipeline_config.yaml and fill in ${MITO_...} paths."""
    paths = storage_paths()

    def fill(match):
        name = match[1]
        if name not in paths and name not in os.environ:
            raise ValueError(f"{path}: ${{{name}}} is not set. Run: source scripts/mito_env.bash")
        return paths.get(name) or os.environ[name]

    lines = [without_comment(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    config = parse_yaml([re.sub(r"\$\{(\w+)\}", fill, line) for line in lines])
    old = [name for name in MOVED_TO_SCRIPTS if name in config]
    if old:
        raise ValueError(f"{path} has the old section {old[0]}. These settings are now at the top of the scripts; "
                         "put values for one run under 'overrides:'.")
    for script in config.get("overrides") or {}:
        if script not in TAKE_OVERRIDES:
            raise ValueError(f"{path}: '{script}' takes no overrides. Possible are {', '.join(TAKE_OVERRIDES)}")
    return config


def code_folders(scripts):
    """Where the pipeline's modules are: scripts/, and tda/ for the method S2 of Stage 4."""
    return scripts, scripts.parent / "tda"


def parse_yaml(lines):
    """
    The small part of YAML that the config uses: "name: value", nested by indentation, and [a, b] lists. Written here because
    PyYAML is not installed on the login server, where runs are planned.
    """
    root = {}
    open_levels = [(-1, root)]                      # (indentation, its dictionary), the innermost last
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        name, colon, value = line.strip().partition(":")
        if not colon or name.startswith("- "):
            raise ValueError(f"line {number} of the config: expected 'name: value', found '{line.strip()}'")
        indent = len(line) - len(line.lstrip())
        while indent <= open_levels[-1][0]:
            open_levels.pop()
        parent = open_levels[-1][1]
        if value.strip():
            parent[name] = parse_value(value.strip())
        else:
            parent[name] = {}
            open_levels.append((indent, parent[name]))
    return root


def parse_value(text):
    if text.startswith("[") and text.endswith("]"):
        return [parse_value(item.strip()) for item in text[1:-1].split(",") if item.strip()]
    if text[0] in "'\"" and text[-1] == text[0]:
        return text[1:-1]
    if text in ("true", "false"):
        return text == "true"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def without_comment(line):
    """A # starts a comment, unless it is inside quotes."""
    quote = None
    for i, letter in enumerate(line):
        if quote:
            quote = None if letter == quote else quote
        elif letter in "'\"":
            quote = letter
        elif letter == "#" and (i == 0 or line[i - 1].isspace()):
            return line[:i].rstrip()
    return line.rstrip()


def use_settings(config, *scripts):
    """
    Put the config's overrides into the given script modules.
    Returns every setting in use, by script, for the provenance file.
    """
    used = {}
    for script in scripts:
        name = Path(script.__file__).stem
        settings = {k: v for k, v in vars(script).items() if k.isupper() and isinstance(v, (bool, int, float, str, tuple))}
        for key, value in ((config.get("overrides") or {}).get(name) or {}).items():
            if key not in settings:
                raise ValueError(f"overrides: {name} has no setting '{key}'. It has: {', '.join(settings)}")
            settings[key] = tuple(value) if isinstance(value, list) else value
            setattr(script, key, settings[key])
        used[name] = settings
    return used
