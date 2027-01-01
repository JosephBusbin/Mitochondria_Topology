"""Stage 4 with its default method, S0, from start to end, with a stand-in for ilastik, and its filters. S2 is tested in test_s2_recording.py."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy import ndimage

from helpers import SCRIPTS, install_fake_ilastik
import stage4_segment as s4
from tiff_io import read_tiff, write_tiff

SIZE = {"dx_um": 0.2, "dy_um": 0.2, "dz_um": 1.0, "dt_s": 10.0}


class TestStage(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.paths = install_fake_ilastik(self.folder, s4.CLASSIFIER)
        image = np.zeros((3, 6, 60, 60), np.float32)
        image[:, 2:4, 10:14, 10:18] = 1
        image[:, 2:4, 40:44, 30:38] = 1
        image[1] = 0                                                   # a frame without mitochondria
        self.image = (ndimage.gaussian_filter(image, (0, 0.5, 1, 1)) * 50000).astype(np.uint16)
        self.cell = np.ones(self.image.shape[1:], np.uint8)

    def run_stage(self, settings=""):
        write_tiff(self.folder / "m_mito_norm.tif", self.image, SIZE)
        write_tiff(self.folder / "m_cell_mask.tif", self.cell)
        (self.folder / "m_provenance.json").write_text(json.dumps({"calibration": SIZE, "kept": 1}))
        config = self.folder / "c.yaml"
        config.write_text("paths:\n" + "".join(f"  {k}: {v}\n" for k, v in self.paths.items())
                          + (f"overrides:\n  stage4_segment:\n{settings}" if settings else ""))
        return subprocess.run([sys.executable, SCRIPTS / "stage4_segment.py", "--config", config, "--movie-id", "m",
                               "--work-dir", self.folder], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "SLURM_CPUS_PER_TASK": "3",
                                                                                               "SLURM_MEM_PER_NODE": "10000", "USER": "t"})

    def record(self):
        return json.loads((self.folder / "m_provenance.json").read_text())

    def test_finds_the_objects_and_records_what_it_did(self):
        run = self.run_stage()
        self.assertEqual(run.returncode, 0, run.stderr)
        labels, info = read_tiff(self.folder / "m_mito_labels.tif", axes="TZYX")
        self.assertEqual([int(f.max()) for f in labels], [2, 0, 2])
        self.assertAlmostEqual(info["PhysicalSizeX"], 0.2)
        record = self.record()
        self.assertEqual(record["kept"], 1)                            # Stage 3's part is not lost
        self.assertEqual(record["stage4_segmentation_metrics"]["total_instances_across_time"], 4)
        self.assertEqual((record["settings"]["stage4_segment"]["METHOD"], record["settings"]["stage4_segment"]["FOREGROUND_PROBABILITY"]), ("S0", 0.5))
        self.assertEqual(record["settings"]["split_touching"]["SEED_SPACING_XY_UM"], 0.4)
        self.assertFalse(list(self.folder.glob("*.npy")))

    def test_ilastik_gets_the_limits_of_the_job(self):
        self.run_stage()
        call = json.loads((self.folder / "ilastik_call.json").read_text())
        self.assertEqual((call["threads"], call["ram"]), ("3", "6000"))

    def test_an_override_reaches_the_script(self):
        self.assertEqual(self.run_stage("    MIN_VOLUME_UM3: 1000\n").returncode, 0)
        self.assertEqual(read_tiff(self.folder / "m_mito_labels.tif")[0].max(), 0)

    def test_an_unknown_method_is_refused(self):
        run = self.run_stage("    METHOD: S9\n")
        self.assertEqual(run.returncode, 1)
        self.assertIn("not S0 or S2", run.stderr)

    def test_stops_if_most_of_the_cell_is_foreground(self):
        self.cell[:] = 0
        self.cell[2:4, 10:14, 10:18] = 1
        self.image[1] = self.image[0]
        self.assertEqual(self.run_stage().returncode, s4.EXIT_BAD_CLASSIFIER)
        self.assertEqual(self.record()["stage4_status"], "FAIL_IMPLAUSIBLE_FOREGROUND")
        self.assertFalse((self.folder / "m_mito_labels.tif").exists())

    def test_stops_without_a_valid_classifier(self):
        (self.folder / "models" / s4.CLASSIFIER).write_bytes(b"")
        run = self.run_stage()
        self.assertEqual(run.returncode, 1)
        self.assertIn("No valid ilastik project", run.stderr)

    def test_stops_if_ilastik_answers_in_another_shape(self):
        program = self.folder / "fake_ilastik.py"
        program.write_text(program.read_text().replace("axis=-1).astype(np.float32)", "axis=-1).astype(np.float32).swapaxes(0, 1)"))
        run = self.run_stage()
        self.assertEqual(run.returncode, 1)
        self.assertIn("ilastik's answer has the shape", run.stderr)

    def test_stops_if_ilastik_fails(self):
        (self.folder / "fake_ilastik.py").write_text("#!/bin/sh\necho no memory >&2\nexit 3\n")
        run = self.run_stage()
        self.assertEqual(run.returncode, 1)
        self.assertIn("no memory", run.stderr)


class TestFilters(unittest.TestCase):
    def test_small_objects_go_and_numbers_close_up(self):
        labels = np.array([[1, 1, 1, 0, 2, 0, 5, 5, 5]])
        np.testing.assert_array_equal(s4.drop_small(labels, 3), [[1, 1, 1, 0, 0, 0, 2, 2, 2]])
        self.assertEqual(s4.drop_small(np.zeros((2, 2), int), 3).max(), 0)

    def test_doubtful_objects_go(self):
        labels = np.array([[1, 1, 0, 2, 2]])
        np.testing.assert_array_equal(s4.drop_doubtful(labels, np.array([[0.9, 0.3, 1, 0.6, 0.2]])), [[1, 1, 0, 0, 0]])

    def test_every_frame_is_split_with_the_one_before_in_view(self):
        """Two spots that nearly touch in the second frame stay two, because they were two in the first."""
        spots = np.zeros((2, 5, 40, 50), np.float32)
        spots[0, 1:4, 12:18, 10:19] = spots[0, 1:4, 12:18, 23:32] = 1
        spots[1, 1:4, 12:18, 10:20] = spots[1, 1:4, 12:18, 21:31] = 1
        spots[1, 1:4, 13:17, 20:21] = 0.4
        image = ndimage.gaussian_filter(spots, (0, 0.5, 1, 1))
        with mock.patch("split_touching.SEED_PROMINENCE_UM", 5.0):
            count = lambda frames: [int(f.max()) for f in s4.find_objects(image[frames] * 50000, (image[frames] > 0.15) * 1.0, (1.0, 0.19, 0.19))]
            self.assertEqual(count([1]), [1])
            self.assertEqual(count([0, 1]), [2, 2])

    def test_the_box_stays_inside_the_image(self):
        foreground = np.zeros((4, 100, 100), bool)
        foreground[0, 5, 50] = True
        self.assertEqual(foreground[s4.box_around(foreground)].shape, (2, 22, 33))

    def test_the_box_changes_nothing(self):
        rng = np.random.default_rng(1)
        image = ndimage.gaussian_filter(rng.random((2, 6, 80, 80)), (0, 0.5, 2, 2)).astype(np.float32)
        probability = np.zeros_like(image)
        probability[:, 1:5, 30:50, 30:50] = (image > np.quantile(image, 0.6))[:, 1:5, 30:50, 30:50]
        boxed = s4.find_objects(image, probability, (1, 0.2, 0.2))
        with mock.patch.object(s4, "BOX_MARGIN", (6, 80, 80)):
            np.testing.assert_array_equal(boxed, s4.find_objects(image, probability, (1, 0.2, 0.2)))


if __name__ == "__main__":
    unittest.main()
