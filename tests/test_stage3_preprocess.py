"""Stage 3 from start to end on made-up recordings, and its single steps."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy import ndimage

from helpers import REPO, SCRIPTS
import fingerprints
import stage3_preprocess as s3
from tiff_io import read_tiff, write_tiff

SIZE = {"dx_um": 0.32, "dy_um": 0.32, "dz_um": 1.0, "dt_s": 30.0}


def cell_with_mitochondria():
    """A cell body with a process, 220 mitochondria in it, and a second channel that shows three separate blobs."""
    rng = np.random.default_rng(11)
    z, y, x = np.ogrid[:12, :96, :96]
    cell = ((z - 6) ** 2 * 4 + (y - 22) ** 2 + (x - 48) ** 2 <= 14 ** 2) | ((np.abs(z - 6) <= 2) & (y >= 22) & (y < 88) & (np.abs(x - 48) <= 4))
    points = np.zeros(cell.shape, np.float32)
    inside = np.argwhere(cell)
    points[tuple(inside[rng.choice(len(inside), 220, replace=False)].T)] = 1
    mito = ndimage.gaussian_filter(points, (0.6, 1, 1))
    blobs = np.zeros_like(points)
    for middle in (12, 48, 84):
        blobs[3:10, middle - 12:middle + 12, 33:63] = 900
    return cell, points > 0, mito / mito.max() * 1500, blobs


class TestStage(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.cell, self.points, self.mito, self.blobs = cell_with_mitochondria()

    def run_stage(self, *channels, size=SIZE, overrides="", frames=5, moves=None):
        rng = np.random.default_rng(1)
        movie = np.stack([np.stack(channels)] * frames) + rng.normal(100, 3, (frames, len(channels), 12, 96, 96))
        for t, down in enumerate(moves or []):
            movie[t] = ndimage.shift(movie[t], (0, 0, down, 0), order=1, mode="nearest")
        write_tiff(self.folder / "m.ome.tif", np.clip(movie, 0, 65535).astype(np.uint16), size)
        config = self.folder / "c.yaml"
        config.write_text("overrides:\n  stage3_preprocess:\n    BRIGHTEST_VALUE: 50000\n" + overrides)
        return subprocess.run([sys.executable, SCRIPTS / "stage3_preprocess.py", "--config", config, "--input", self.folder / "m.ome.tif",
                               "--work-dir", self.folder / "work"], capture_output=True, text=True)

    def record(self):
        return json.loads((self.folder / "work/m_provenance.json").read_text())

    def test_one_channel(self):
        run = self.run_stage(self.mito)
        self.assertEqual(run.returncode, 0, run.stderr)
        record = self.record()
        self.assertEqual(record["cell_mask"]["source_used"], "mito")
        self.assertIsNone(record["channel_mapping"]["channel_cell"])
        self.assertEqual((record["cell_field"]["n_cell_components"], record["analysis_tier"]), (1, "short"))
        self.assertFalse((self.folder / "work/m_cell_RFP_reg.tif").exists())
        self.assertEqual(record["settings"]["cell_mask"]["MITO_CLOSING_UM"], 3.0)

        x, y, z = record["stage3_preprocessing_metrics"]["crop_origin_xyz_px"]
        cut = read_tiff(self.folder / "work/m_cell_mask.tif", axes="ZYX")[0] > 0
        mask = np.zeros(self.cell.shape, bool)
        mask[z:z + cut.shape[0], y:y + cut.shape[1], x:x + cut.shape[2]] = cut
        self.assertGreater(mask[self.points].mean(), 0.9)               # the outline holds the mitochondria ...
        self.assertLess(mask.sum() / self.cell.sum(), 2.5)              # ... without taking the whole field
        image, info = read_tiff(self.folder / "work/m_mito_norm.tif", axes="TZYX")
        self.assertEqual((image.shape[1:], image.max()), (cut.shape, 50000))
        self.assertAlmostEqual(info["TimeIncrement"], 30.0)
        outside = ndimage.distance_transform_edt(~cut, sampling=(1.0, 0.32, 0.32))[image.max(axis=0) > 0]
        self.assertTrue(1.0 < outside.max() <= 1.5, outside.max())      # um around the cell, not voxels

    def test_a_filled_cell_channel_is_used_and_a_broken_one_is_not(self):
        self.run_stage(self.mito, np.where(self.cell, 600, 0))
        self.assertEqual(self.record()["cell_mask"]["source_used"], "cell_channel")
        self.assertTrue((self.folder / "work/m_cell_RFP_reg.tif").exists())
        self.run_stage(self.mito, self.blobs)
        self.assertEqual(self.record()["cell_mask"]["source_used"], "mito")
        self.assertGreaterEqual(self.record()["cell_mask"]["cell_channel_field"]["n_cell_components"], 3)

    def test_a_cell_that_leaves_the_image_is_reported(self):
        lost = lambda run: [float(r["mask_in_view"]) for r in csv.DictReader(open(self.folder / "work/m_drift_shifts.csv"))]
        run = self.run_stage(self.mito)
        self.assertEqual(lost(run), [1.0] * 5)
        self.assertNotIn("left the image", run.stderr)
        moves = [0, -10, -20, -30, -40]                                 # the cell body ends 8 px from the image's upper edge
        run = self.run_stage(self.mito, moves=moves)
        self.assertLess(lost(run)[-1], 0.6)
        metrics = self.record()["stage3_preprocessing_metrics"]
        self.assertEqual((metrics["min_mask_in_view"], metrics["qc_status"]), (min(lost(run)), "QC_WARNING"))
        self.assertIn("left the image", run.stderr)

    def test_the_mask_is_compressed(self):
        self.run_stage(self.mito)
        mask = self.folder / "work/m_cell_mask.tif"
        self.assertLess(mask.stat().st_size, read_tiff(mask)[0].size / 4)

    def test_noise_alone_stops_the_job(self):
        run = self.run_stage(np.zeros_like(self.mito))
        self.assertEqual(run.returncode, s3.EXIT_NO_SIGNAL)
        self.assertEqual(self.record()["stage3_preprocessing_metrics"]["qc_status"], "FAIL_NO_SIGNAL")

    def test_a_file_without_sizes_is_refused_unless_they_are_given(self):
        run = self.run_stage(self.mito, size={"dx_um": 0.32, "dy_um": 0.32})
        self.assertEqual(run.returncode, 1)
        self.assertIn("dz_um, dt_s", run.stderr)
        run = self.run_stage(self.mito, size=None, overrides="    SIZES_IF_MISSING: [1.0, 0.32, 0.32, 30]\n")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(self.record()["calibration"]["dz_um"], 1.0)

    def test_a_size_of_zero_counts_as_missing(self):
        info = {"PhysicalSizeX": 0.2, "PhysicalSizeY": 0.2, "PhysicalSizeZ": 1.0, "TimeIncrement": 0.0}
        with self.assertRaisesRegex(SystemExit, "does not give dt_s"):
            s3.sizes(info, "m")
        with mock.patch.object(s3, "SIZES_IF_MISSING", (1.0, 0.3, 0.3, 30.0)):
            self.assertEqual(s3.sizes(info, "m"), {"dx_um": 0.2, "dy_um": 0.2, "dz_um": 1.0, "dt_s": 30.0})

    def test_a_misspelled_mask_source_stops_the_job(self):
        run = self.run_stage(self.mito, overrides="    CELL_MASK_FROM: mitto\n")
        self.assertEqual(run.returncode, 1)
        self.assertIn("mitto", run.stderr)


class TestChannels(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.list = self.folder / "choices.csv"
        self.list.write_text("movie_pattern,channel_mito,channel_cell,cell_mask_source,join_pieces,keep_piece\n"
                             "*A1,1,,mito,1@2088;30@3474.5,\n*A*,2,1,,,4@1655\n")
        patch = mock.patch.object(s3, "RECORDING_CHOICES", str(self.list))
        patch.start()
        self.addCleanup(patch.stop)

    def choose(self, movie, n=2, **sidecar):
        if sidecar:
            (self.folder / f"{movie}.channels.json").write_text(json.dumps(sidecar))
        return s3.choose_channels(self.folder / f"{movie}.ome.tif", movie, n)

    def test_the_list_comes_first_and_its_first_fitting_line_counts(self):
        a1 = self.choose("xA1", confidence="agree", channel_mito=2, channel_cell=1)
        self.assertEqual((a1["channel_mito"], a1["channel_cell"], a1["join_pieces"], a1["keep_piece"]), (1, None, {1: 2088.0, 30: 3474.5}, {}))
        self.assertEqual(self.choose("xA2")["keep_piece"], {4: 1655.0})

    def test_the_extraction_is_believed_only_if_it_is_sure(self):
        sure = self.choose("B", confidence="agree", channel_mito=2, channel_cell=1)
        self.assertEqual((sure["channel_mito"], sure["channel_cell"], sure["source"]), (2, 1, "sidecar_auto"))
        unsure = self.choose("C", confidence="conflict", channel_mito=2, channel_cell=1)
        self.assertEqual((unsure["channel_mito"], unsure["source"], unsure["confidence"]), (1, "config_fixed", "conflict"))

    def test_too_few_channels(self):
        self.assertEqual(self.choose("D", n=1)["channel_cell"], None)
        with self.assertRaises(SystemExit), mock.patch.object(s3, "CELL_CHANNEL", 3):
            self.choose("D")

    def test_every_line_of_the_real_list_can_be_read(self):
        with mock.patch.object(s3, "RECORDING_CHOICES", "config/cell_mask_choices.csv"):
            lines = (REPO / "config/cell_mask_choices.csv").read_text().splitlines()[1:]
            for line in lines:
                choice = self.choose("x" + line.split(",")[0].strip("*"), n=1)
                self.assertEqual(choice["cell_mask_source"], "mito")
                self.assertTrue(choice["join_pieces"] or choice["keep_piece"])

    def test_a_decision_reruns_only_its_own_recording(self):
        config = {"overrides": {"stage3_preprocess": {"RECORDING_CHOICES": str(self.list)}}}
        one, other = self.folder / "A1.ome.tif", self.folder / "B.ome.tif"
        before = [fingerprints.decisions_about(config, m) for m in (one, other)]
        self.list.write_text(self.list.read_text().replace("1@2088", "1@2089"))
        after = [fingerprints.decisions_about(config, m) for m in (one, other)]
        self.assertNotEqual(before[0], after[0])
        self.assertEqual(before[1], after[1])


class TestSteps(unittest.TestCase):
    def test_haze_goes_and_a_mitochondrion_stays(self):
        mito = np.full((1, 1, 80, 80), 1000, np.float32)
        mito[0, 0, 38:42, 40:43] = 6000
        s3.remove_haze(mito)
        self.assertLess(np.median(mito), 100)
        self.assertGreater(mito[0, 0, 40, 41], 3000)

    def test_contrast(self):
        rng = np.random.default_rng(0)
        mask = np.zeros((5, 120, 120), bool)
        mask[1:4, 40:80, 40:80] = True
        noise = rng.normal(100, 3, (6, 5, 120, 120)).astype(np.float32)
        self.assertLess(s3.measure_contrast(noise, mask, (1, 0.2, 0.2))["contrast_sigma"], 3)
        noise[:, 2, 50:53, 50:53] += 60
        self.assertGreater(s3.measure_contrast(noise, mask, (1, 0.2, 0.2))["contrast_sigma"], 3)

    def test_bleaching_is_undone_without_inventing_bright_voxels(self):
        rng = np.random.default_rng(42)
        first = rng.integers(100, 20000, (12, 64, 64)).astype(np.float32)
        restored = s3.match_brightness(first * 0.45, first)
        self.assertLess(abs(np.percentile(restored, 99) / np.percentile(first, 99) - 1), 0.02)
        self.assertLessEqual(restored.max(), first.max())

    def test_depth_is_corrected_only_if_the_cell_gets_darker(self):
        mask = np.zeros((16, 64, 64), bool)
        mask[:, 16:48, 16:48] = True
        mito = np.ones((2, 16, 64, 64), np.float32)
        even = np.where(mask, 400, 100).astype(np.float32)[None]
        self.assertEqual(s3.correct_depth(mito, even, mask), (0.0, False))
        self.assertEqual(mito.max(), 1)
        darker = np.where(mask, 100 + 300 * np.exp(-0.08 * np.arange(16))[:, None, None], 100).astype(np.float32)[None]
        self.assertTrue(s3.correct_depth(mito, darker, mask)[1])
        self.assertAlmostEqual(float(mito.max()), min(s3.DEPTH_MAX_GAIN, np.exp(0.08 * 15)), delta=0.15)
        self.assertEqual(s3.correct_depth(mito, None, mask), (None, False))


if __name__ == "__main__":
    unittest.main()
