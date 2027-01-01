"""recording.py, matching.py, count_objects.py, pictures.py and report.py on one small made-up recording."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import helpers
import count_objects
import matching
import recording as rec
import report
import s2
from test_s2 import blobs, camera
from recording import Recording
from tiff_io import read_tiff, write_tiff

FRAMES, SHAPE = 10, (10, 120, 120)
SIZE = {"PhysicalSizeX": 0.2, "PhysicalSizeY": 0.2, "PhysicalSizeZ": 1.0, "TimeIncrement": 30.0}
PLACES = [(4, 45, 45), (4, 45, 70), (5, 70, 45), (5, 70, 72)]
CROP, HOT = (2, 30, 30), (100, 12)


def make_recording(folder):
    """Four resting mitochondria in a cell that drifts by one pixel per frame, seen in channel 2, and one hot pixel."""
    random = np.random.default_rng(5)
    drift = np.array([(0, -t, 0) for t in range(FRAMES)])           # what the pipeline would measure: the shift back
    raw = np.zeros((FRAMES, 2, *SHAPE), np.uint16)
    for t in range(FRAMES):
        raw[t, 1] = camera(np.roll(blobs(SHAPE, *PLACES), t, axis=1), random)
        raw[t, 1, :, HOT[0], HOT[1]] += 500
    write_tiff(folder / "m.ome.tif", raw, SIZE, axes="TCZYX")
    out, work = folder / "out", folder / "work" / "m"
    mask = np.zeros((6, 60, 60), np.uint8)
    mask[:, 5:55, 5:55] = 1
    labels = np.zeros((FRAMES, 6, 60, 60), np.uint16)
    for n, place in enumerate(PLACES[:3], start=5):                 # the pipeline misses one, and numbers with gaps
        z, y, x = np.array(place) - CROP
        labels[:, z, y - 2:y + 3, x - 2:x + 3] = n
    for place in (out, work):
        write_tiff(place / "m_cell_mask.tif", mask, SIZE, axes="ZYX")
        (place / "m_provenance.json").write_text(json.dumps({
            "calibration": {"dz_um": 1.0, "dy_um": 0.2, "dx_um": 0.2, "dt_s": 30.0}, "channel_mapping": {"channel_mito": 2},
            "stage3_preprocessing_metrics": {"crop_origin_xyz_px": CROP[::-1]}}))
        with open(place / "m_drift_shifts.csv", "w", newline="") as f:
            table = csv.writer(f)
            table.writerow(["frame", "dx_px", "dy_px", "dz_px"])
            table.writerows([t, *d[::-1]] for t, d in enumerate(drift))
    write_tiff(work / "m_mito_labels.tif", labels, SIZE, axes="TZYX", compression="zlib")
    (folder / "list.tsv").write_text(f"no7\t{folder}/m.ome.tif\t{out}\n")


class WholeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.folder = Path(cls.temporary.name)
        make_recording(cls.folder)
        cls.message = cls.run_script("count_objects", "--label", "no7", "--list", cls.folder / "list.tsv", "--compare", cls.folder / "work", "--out", cls.folder / "results")
        cls.result = json.loads((cls.folder / "results/no7.json").read_text())

    @classmethod
    def run_script(cls, name, *args, expect=0):
        done = subprocess.run([sys.executable, helpers.REPO / f"tda/{name}.py", *map(str, args)], capture_output=True, text=True,
                              env={**__import__("os").environ, "PYTHONPATH": str(helpers.SCRIPTS)})
        assert done.returncode == expect, done.stdout + done.stderr
        return done.stdout + done.stderr

    def lines(self, what, method):
        return [line for line in self.result[what] if line["method"] == method]

    def test_counts(self):
        counts = [f["objects"] for f in self.lines("frames", "S2")]
        self.assertEqual((min(counts), np.median(counts)), (4, 4))
        self.assertLessEqual(sum(counts) - 4 * FRAMES, s2.FALSE_SHARE * sum(counts))    # S2 lets a few noise peaks through
        self.assertEqual([f["objects"] for f in self.lines("frames", "S0")], [3] * FRAMES)
        self.assertEqual(self.result["settings"]["s2"]["CUT"], 0.7)

    def test_places_have_the_drift_removed(self):
        with open(self.folder / "results/no7_objects.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        for method, places in (("S2", PLACES), ("S0", PLACES[:3])):
            for t in (0, FRAMES - 1):
                found = np.array(sorted([float(r[k]) for k in ("z_um", "y_um", "x_um")] for r in rows if (r["method"], r["t"]) == (method, str(t))))
                np.testing.assert_allclose(found, np.array(sorted(places)) * (1, 0.2, 0.2), atol=0.45)

    def test_resting_objects_are_found_again(self):
        for method, least in (("S2", 4 / 5), ("S0", 1)):                # 4 of 5: a noise peak is not there again
            pairs = self.lines("pairs", method)
            self.assertEqual((len(pairs), np.median([p["found"] for p in pairs]), {p["by_chance"] for p in pairs}), (FRAMES - 1, 1.0, {0.0}))
            self.assertGreaterEqual(min(p["found"] for p in pairs), least)

    def test_a_second_start_uses_the_finished_blocks(self):
        self.assertIn("frames 0 to 7", self.message)
        args = ("count_objects", "--label", "no7", "--list", self.folder / "list.tsv", "--compare", self.folder / "work", "--out", self.folder / "results")
        self.assertNotIn("frames 0 to 7", self.run_script(*args))
        (self.folder / "results/no7.part/0008.json").unlink()
        again = self.run_script(*args)
        self.assertTrue("frames 8 to 9" in again and "frames 0 to 7" not in again)
        self.assertEqual(json.loads((self.folder / "results/no7.json").read_text()), self.result)

    def test_labels_made_with_another_mask_are_refused(self):
        other = self.folder / "other/m"
        other.mkdir(parents=True)
        for file in (self.folder / "work/m").iterdir():
            (other / file.name).write_bytes(file.read_bytes())
        (other / "m_drift_shifts.csv").write_text("frame,dx_px,dy_px,dz_px\n")
        self.assertIn("another m_drift_shifts.csv", self.run_script("count_objects", "--label", "no7", "--list", self.folder / "list.tsv", "--compare",
                                                                    self.folder / "other", "--out", self.folder / "results2", expect=1))

    def test_the_same_mask_may_be_stored_differently(self):
        """The masks of finished recordings were compressed later."""
        other = self.folder / "compressed/m"
        other.mkdir(parents=True)
        for file in (self.folder / "work/m").iterdir():
            (other / file.name).write_bytes(file.read_bytes())
        mask, info = read_tiff(other / "m_cell_mask.tif", axes="ZYX")
        write_tiff(other / "m_cell_mask.tif", mask, info, axes="ZYX", compression="zlib")
        self.assertNotEqual((other / "m_cell_mask.tif").read_bytes(), (self.folder / "work/m/m_cell_mask.tif").read_bytes())
        recording = Recording(self.folder / "m.ome.tif", other)
        self.assertEqual(count_objects.pipeline_labels(recording, self.folder / "work").parent, self.folder / "work/m")
        write_tiff(other / "m_cell_mask.tif", 0 * mask, info, axes="ZYX", compression="zlib")
        with self.assertRaisesRegex(SystemExit, "another m_cell_mask.tif"):
            count_objects.pipeline_labels(Recording(self.folder / "m.ome.tif", other), self.folder / "work")

    def test_the_drift_file_may_have_more_columns(self):
        """Stage 3 writes mask_in_view since the corrected masks. The shifts are what counts."""
        other = self.folder / "more_columns/m"
        other.mkdir(parents=True)
        for file in (self.folder / "work/m").iterdir():
            (other / file.name).write_bytes(file.read_bytes())
        first, *lines = (other / "m_drift_shifts.csv").read_text().splitlines()
        (other / "m_drift_shifts.csv").write_text("\n".join([f"{first},mask_in_view", *(f"{line},1.0" for line in lines)]) + "\n")
        recording = Recording(self.folder / "m.ome.tif", other)
        self.assertEqual(count_objects.pipeline_labels(recording, self.folder / "work").parent, self.folder / "work/m")

    def test_labels_made_with_the_other_method_are_refused(self):
        """The pipeline can use either method, so its folders do not always hold S0's objects."""
        recording = Recording(self.folder / "m.ome.tif", self.folder / "out")
        record = self.folder / "work/m/m_provenance.json"
        before = record.read_text()
        self.addCleanup(record.write_text, before)
        record.write_text(json.dumps({**json.loads(before), "stage4_segmentation_metrics": {"method": "S2"}}))
        with self.assertRaisesRegex(SystemExit, "made with S2, not S0"):
            count_objects.pipeline_labels(recording, self.folder / "work")
        self.assertEqual(count_objects.pipeline_labels(recording, self.folder / "work", "S2").parent, self.folder / "work/m")

    def test_report(self):
        self.run_script("report", "--results", self.folder / "results", "--out", self.folder / "report")
        with open(self.folder / "report/summary.csv", newline="") as f:
            row = next(csv.DictReader(f))
        self.assertEqual((row["number"], row["S2_count"], row["S0_count"], row["S2_found_again_pct"], row["S2_pairs"]), ("7", "4.0", "3.0", "100.0", "9"))
        for name in ("counts_over_time.png", "found_again.png"):
            self.assertGreater((self.folder / "report" / name).stat().st_size, 5000)

    def test_the_legend_names_only_methods_with_results(self):
        only_s2 = {**self.result, **{what: self.lines(what, "S2") for what in ("frames", "pairs")}}
        for result, names in ((self.result, ["S2", "by chance", "S0 (default)"]), (only_s2, ["S2", "by chance"])):
            with mock.patch.object(report, "save") as save:
                report.found_again([result], [report.summary(result, {})], None)
            self.assertEqual([text.get_text() for text in save.call_args[0][0].legends[0].get_texts()], names)

    def test_blind_pictures_do_not_give_the_methods_away(self):
        args = ("pictures", "--label", "no7", "--list", self.folder / "list.tsv", "--compare", self.folder / "work", "--out", self.folder / "pictures")
        message = self.run_script(*args, "--blind")
        self.assertFalse("S0" in message or "S2" in message, message)
        key = json.loads((self.folder / "pictures/no7_key.json").read_text())
        self.assertEqual(sorted(key["methods"].values()), ["S0", "S2"])
        self.assertIn("most objects only S2 has", key["places"])
        self.assertNotIn("most objects only S0 has", key["places"])

    def test_the_hot_pixel_is_found_and_repaired(self):
        recording = rec.Recording(self.folder / "m.ome.tif", self.folder / "out")
        self.assertEqual(recording.hot_pixels(range(8)), [HOT])
        image = recording.movie.read(0)
        self.assertLess(rec.repair(image, [HOT])[:, HOT[0], HOT[1]].max(), 200)
        self.assertGreater(image[:, HOT[0], HOT[1]].min(), 500)


class ContrastTest(unittest.TestCase):
    def test_it_does_not_follow_the_blur_of_s2(self):
        """report.py calls recordings dim below a fixed contrast. The limit would change its meaning with the blur."""
        image = blobs((3, 40, 40), (1, 20, 20))
        labels = (image > 200).astype(int)
        values = []
        for blur in (0.7, 1.4):
            with mock.patch.object(s2, "BLUR_PX", blur):
                values.append(count_objects.contrast(image, labels))
        self.assertGreater(values[0], 100)
        self.assertEqual(*values)


class MatchingTest(unittest.TestCase):
    def test_pairs_are_one_to_one_and_the_nearest(self):
        a, b = np.array([(0, 0, 0), (0, 0, 0.5)]), np.array([(0, 0, 0.4), (0, 0, 9), (1.4, 0, 0.0)])
        self.assertEqual([list(map(int, side)) for side in matching.pair_up(a, b)], [[0, 1], [2, 0]])
        self.assertEqual(len(matching.pair_up(a, np.zeros((0, 3)))[0]), 0)

    def test_chance(self):
        grid = np.array([(0, 3.0 * y, 3.0 * x) for y in range(10) for x in range(10)])
        found, by_chance = matching.found_again(grid, grid)
        self.assertEqual((found, by_chance), (1.0, 0.9))


if __name__ == "__main__":
    unittest.main()
