"""Shared by the tests: find the scripts, and a stand-in for ilastik."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
sys.path[:0] = [str(SCRIPTS), str(REPO / "tda")]

FAKE_ILASTIK = '''#!{python}
import json, os, sys
sys.path.insert(0, {scripts!r})
import numpy as np
from scipy import ndimage
from tiff_io import read_tiff
options = dict(a.split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
assert options["--output_format"] == "numpy" and options["--output_axis_order"] == "tzyxc", options
image = read_tiff(sys.argv[-1], axes="TZYX")[0].astype(np.float32)
smooth = ndimage.gaussian_filter(image, (0, 0, 1, 1)) - 0.5 * ndimage.gaussian_filter(image, (0, 0, 6, 6))
mito = np.clip(smooth / 12500, 0, 1)
np.save(options["--output_filename_format"], np.stack([mito, 1 - mito], axis=-1).astype(np.float32))
with open({log!r}, "w") as f:
    json.dump(dict(options=sys.argv[1:], threads=os.environ.get("LAZYFLOW_THREADS"), ram=os.environ.get("LAZYFLOW_TOTAL_RAM_MB")), f)
'''


def install_fake_ilastik(folder: Path, classifier: str) -> dict:
    """A program that answers like ilastik: bright spots are mitochondria. Returns the config's paths."""
    models = folder / "models"
    models.mkdir(parents=True, exist_ok=True)
    (models / classifier).write_bytes(b"\x89HDF\r\n\x1a\n" + b"\0" * 64)
    program = folder / "fake_ilastik.py"
    program.write_text(FAKE_ILASTIK.format(python=sys.executable, scripts=str(SCRIPTS), log=str(folder / "ilastik_call.json")))
    program.chmod(0o755)
    return {"models_dir": str(models), "ilastik_bin": str(program)}
