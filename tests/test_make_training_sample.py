"""make_training_sample.py: the right frames, with their pixel size."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import SCRIPTS
from tiff_io import read_tiff, write_tiff


class SampleTest(unittest.TestCase):
    def test_first_middle_and_last_frame(self):
        folder = Path(tempfile.mkdtemp())
        images = np.arange(10, dtype=np.uint16)[:, None, None, None] * np.ones((1, 3, 8, 8), np.uint16)
        write_tiff(folder / "a_mito_norm.tif", images, {"PhysicalSizeX": 0.2, "PhysicalSizeY": 0.2, "PhysicalSizeZ": 1.0}, axes="TZYX")
        subprocess.run([sys.executable, SCRIPTS / "make_training_sample.py", folder / "a_mito_norm.tif", "--out", folder / "out"], check=True, capture_output=True)
        sample, info = read_tiff(folder / "out/a_mito_norm_t0-5-9.tif", axes="TZYX")
        self.assertEqual(sample[:, 0, 0, 0].tolist(), [0, 5, 9])
        self.assertAlmostEqual(info["PhysicalSizeX"], 0.2)
        self.assertIn("0;5;9", (folder / "out/training_manifest.csv").read_text())


if __name__ == "__main__":
    unittest.main()
