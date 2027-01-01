"""Stages 3 to 5 one after the other on a small made-up recording with a known answer."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage

from helpers import REPO, SCRIPTS, install_fake_ilastik
from tiff_io import read_tiff, write_tiff

FRAMES = 5


def recording():
    """
    A cell with two mitochondria: one stays in the cell body, one moves 3 pixels (0.48 um) per frame along the process.
    The whole cell drifts by 1 pixel down and 2 to the left per frame.
    """
    movie = np.zeros((FRAMES, 2, 10, 96, 96), np.float32)
    z, y, x = np.ogrid[:10, :96, :96]
    body = (z - 5) ** 2 * 4 + (y - 22) ** 2 + (x - 48) ** 2 <= 14 ** 2
    process = (np.abs(z - 5) <= 2) & (y >= 22) & (y < 88) & (np.abs(x - 48) <= 4)
    for t in range(FRAMES):
        rods = np.zeros(body.shape, np.float32)
        rods[4:7, 16:20, 40:48] = 1
        rods[4:7, 40 + 3 * t:48 + 3 * t, 46:50] = 1
        movie[t, 0] = ndimage.gaussian_filter(rods, (0.6, 1, 1)) * 400
        movie[t, 1][body | process] = 300
        movie[t] = np.roll(movie[t], (t, -2 * t), axis=(-2, -1))
    movie += np.random.default_rng(7).normal(100, 3, movie.shape)
    return np.clip(movie, 0, 65535).astype(np.uint16)


class WholePipelineTest(unittest.TestCase):
    def test_two_mitochondria_are_found_and_followed_with_the_default_method(self):
        self.run_and_check("")

    def test_two_mitochondria_are_found_and_followed_with_the_other_method(self):
        self.run_and_check("overrides:\n  stage4_segment:\n    METHOD: S2\n")

    def run_and_check(self, overrides):
        folder = Path(tempfile.mkdtemp()) / "m"
        folder.mkdir()
        write_tiff(folder / "m.ome.tif", recording(), {"PhysicalSizeX": 0.16, "PhysicalSizeY": 0.16, "PhysicalSizeZ": 1.0, "TimeIncrement": 11.7})
        paths = install_fake_ilastik(folder, "bestman_mito_2d_v4.ilp")
        config = folder / "c.yaml"
        config.write_text("paths:\n" + "".join(f"  {name}: \"{path}\"\n" for name, path in paths.items()) + overrides)
        for script, what in (("stage3_preprocess", ("--input", folder / "m.ome.tif")), ("stage4_segment", ("--movie-id", "m")),
                             ("stage5a_track", ("--movie-id", "m")), ("stage5b_profile", ("--movie-id", "m"))):
            done = subprocess.run([sys.executable, SCRIPTS / f"{script}.py", "--config", config, *what, "--work-dir", folder], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        for ending in ("drift_shifts.csv", "tracks.csv", "tracks.xml", "arbor.swc", "snt_mitolandscape_tracks.csv", "process_0.5um_profile.csv"):
            self.assertGreater((folder / f"m_{ending}").stat().st_size, 0, ending)
        labels = read_tiff(folder / "m_mito_labels.tif", axes="TZYX")[0]
        self.assertEqual([len(np.unique(frame)) - 1 for frame in labels], [2] * FRAMES)
        with open(folder / "m_edges.csv", newline="") as f:
            steps = sorted(float(edge["DISPLACEMENT"]) for edge in csv.DictReader(f))
        self.assertEqual(len(steps), 2 * (FRAMES - 1))
        self.assertLess(steps[FRAMES - 2], 0.15)
        self.assertAlmostEqual(steps[-1], 0.48, delta=0.12)
        self.check_time_series(folder)
        self.check_readme_graphics(folder)
        self.check_quality_report(folder)
        return folder

    def check_time_series(self, folder):
        (folder / "conditions.csv").write_text("number,movie_id\n1,m\n")
        (folder / "qc_dashboard.csv").write_text(f"movie_id,cohort,movie_path,channel_mito\nm,.,{folder / 'm.ome.tif'},1\n")
        draw = lambda number: subprocess.run([sys.executable, SCRIPTS / "plot_time_series.py", "--results", folder, "--work-root", folder.parent, "--number", number,
                                              "--conditions", folder / "conditions.csv", "--out-dir", folder / "figure"], capture_output=True, text=True)
        self.assertEqual(draw("7").stderr.strip(), f"[ERROR] {folder / 'conditions.csv'} has no recording number 7")
        done = draw("1")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertGreater((folder / "figure/time_series_1.png").stat().st_size, 0)
        with open(folder / "figure/time_series_1.csv", newline="") as f:
            self.assertEqual([float(row["number"]) for row in csv.DictReader(f)], [2] * FRAMES)

    def check_quality_report(self, folder):
        report = [sys.executable, SCRIPTS / "quality_report.py", "--work-dir", folder, "--movie-id", "m"]
        done = subprocess.run(report, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"STAGE 3(.|\n)*STAGE 4(.|\n)*STAGE 5(.|\n)*tracks: 2, ")
        path = folder / "m_provenance.json"
        path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text()).items() if k != "settings"}))
        done = subprocess.run(report, capture_output=True, text=True)
        self.assertIn("made before the settings were recorded", done.stderr)

    def check_readme_graphics(self, folder):
        done = subprocess.run([sys.executable, SCRIPTS / "readme_graphics.py", "recording", "--movie", folder / "m.ome.tif", "--folder", folder,
                               "--out-dir", folder / "graphics", "--loop-at", "1", "5", "10", "12"], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("slices 3 to 7, window at y 10, x 12", done.stdout)
        for name in ("pipeline_graphic.png", "example_tracking.gif"):
            self.assertTrue(0 < (folder / "graphics" / name).stat().st_size < 1_000_000, name)


if __name__ == "__main__":
    unittest.main()
