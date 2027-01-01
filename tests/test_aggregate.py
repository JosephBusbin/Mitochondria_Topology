"""The common tables, the edge check, and lists filled in by hand."""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from helpers import REPO, SCRIPTS
import aggregate as ag

SIZE = {"dx_um": 0.2, "dy_um": 0.2, "dz_um": 1.0, "dt_s": 10.0}
FORM = "number,movie_id,segmentation (good/too many/too few),tracks (good/bad),events (real/not real/unsure),keep (y/n),notes\n"


class TestEdge(unittest.TestCase):
    """A margin of 5 um is 25 px, 2 um is 2 slices: the cell lies at x 75-125, y 45-55, z 7-23."""
    box = {"crop_origin_xyz_px": [50, 20, 5], "cropped_dimensions_xyz_px": [100, 60, 20]}
    image = {"size_x": "200", "size_y": "100", "size_z": "30"}

    def distance(self, *drift, box=None):
        path = Path(tempfile.mkdtemp()) / "d.csv"
        path.write_text("dx_px,dy_px,dz_px\n" + "".join(f"{x},{y},{z}\n" for x, y, z in drift))
        return ag.distance_to_edge(box or self.box, SIZE, self.image, path, (5.0, 2.0))

    def test_in_the_middle(self):
        self.assertEqual(self.distance((0, 0, 0)), (9.0, 7.0))
        self.assertEqual(ag.edge_flag(9.0, 7.0), "OK")

    def test_drifted_out_of_the_image(self):
        xy, z = self.distance((0, 0, 0), (80, 0, 0))                # in this frame it was really 80 px further left
        self.assertAlmostEqual(xy, -1.0)
        self.assertEqual(ag.edge_flag(xy, z), "LEAVES_FRAME_XY")

    def test_the_direction_of_the_drift_counts(self):
        left = {**self.box, "crop_origin_xyz_px": [30, 20, 5]}      # x 55-105
        self.assertAlmostEqual(self.distance((60, 0, 0), box=left)[0], -1.0)
        self.assertAlmostEqual(self.distance((-60, 0, 0), box=left)[0], 7.0)

    def test_cut_at_the_first_slice(self):
        xy, z = self.distance((0, 0, 0), box={**self.box, "crop_origin_xyz_px": [50, 20, 0]})
        self.assertEqual((z, ag.edge_flag(xy, z)), (0.0, "AT_Z_END"))

    def test_unknown(self):
        self.assertEqual(ag.distance_to_edge({}, SIZE, self.image, Path("none"), (5, 2)), (None, None))
        self.assertEqual((ag.edge_flag(None, None), ag.edge_flag(3.0, 1.0)), ("", "NEAR_EDGE_XY"))


class TestLists(unittest.TestCase):
    def file(self, text):
        path = Path(tempfile.mkdtemp()) / "l.csv"
        path.write_text(text)
        return path

    def test_review_filled_in_by_hand(self):
        review = ag.read_review(self.file(FORM + "1,a,good,good,real,y\n2,b, Too many, bad, Unsure, y, noisy, but usable\n3,c,good,good,unsure,n,\n"))
        self.assertEqual([review[m]["main_set"] for m in "abc"], ["y", "n", "n"])
        self.assertEqual((review["b"]["review_segmentation"], review["b"]["review_notes"]), ("too many", "noisy, but usable"))

    def test_the_new_form_can_be_read_too(self):
        self.assertEqual(ag.read_review(self.file("number,movie_id,segmentation (good),tracks (good/bad),keep (y/n),notes\n1,a,good,good,y,\n"))["a"]["main_set"], "y")

    def test_a_typing_error_or_a_double_line_stops(self):
        for lines in ("1,a,goood,good,real,y,\n", "1,a,good,good,real,y,\n2,a,good,good,real,y,\n"):
            with self.assertRaises(SystemExit):
                ag.read_review(self.file(FORM + lines))

    def test_exclusions(self):
        self.assertEqual(ag.read_exclusions(self.file("# why\nmovie_id,reason\na,copy of b\nc,\n")), {"a": "copy of b", "c": "excluded"})
        self.assertEqual(ag.read_exclusions(Path("none")), {})


class TestRun(unittest.TestCase):
    def test_a_small_run_whose_folder_was_moved(self):
        root = Path(tempfile.mkdtemp())
        run, out, work = root / "run", root / "outputs/y", root / "work/y"
        (run / "lists").mkdir(parents=True)
        (run / "lists/l.txt").write_text("/raw/y/m1.ome.tif\n/raw/y/m2.ome.tif\n/raw/y/m3.ome.tif\n")
        (run / "run_manifest.json").write_text(json.dumps({"run_id": "r", "jobs": {"a": {"phase": "stage3", "stages": "3,4,5", "job_id": "7", "list": "/gone/lists/l.txt"}}}))
        (run / "movie_exclusions.csv").write_text("movie_id,reason\nm3,copy\n")
        for movie in ("m1", "m3"):
            (out / movie).mkdir(parents=True)
            (work / movie).mkdir(parents=True)
            (work / movie / f"{movie}_stage5.done").write_text("x\ncompleted=now\n")
            (out / movie / f"{movie}_provenance.json").write_text(json.dumps({"calibration": SIZE, "stage3_preprocessing_metrics": {"min_mask_in_view": 0.45}}))
        (out / "m1/m1_tracks.csv").write_text("TRACK_ID,NUMBER_SPOTS,NUMBER_SPLITS\n0,5,0\n")
        (run / "sacct.txt").write_text("7_1|COMPLETED|0:0|00:10:00|\n7_2|FAILED|1:0|00:01:00|\n")
        env = {**os.environ, "MITO_OUTPUT_ROOT": str(root / "outputs"), "MITO_SCRATCH_ROOT": str(root / "work")}
        done = subprocess.run([sys.executable, SCRIPTS / "aggregate.py", "--run-dir", run, "--sacct-file", run / "sacct.txt"], env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

        rows = {r["movie_id"]: r for r in csv.DictReader(open(run / "results/qc_dashboard.csv"))}
        self.assertEqual((rows["m1"]["stage45_state"], rows["m1"]["protocol"], rows["m3"]["excluded"], rows["m1"]["min_mask_in_view"]),
                         ("COMPLETED", "dt10.0_dz1.00_dxy0.200", "copy", "0.45"))
        self.assertEqual([(r["movie_id"], r["reason"]) for r in csv.DictReader(open(run / "results/failures.csv"))], [("m2", "STAGE45_FAILED (exit 1)")])
        self.assertEqual((run / "results/all_tracks.csv").read_text().splitlines(),
                         ["movie_id,cohort,protocol,mito_label,TRACK_ID,NUMBER_SPOTS", "m1,y,dt10.0_dz1.00_dxy0.200,,0,5"])
        self.assertTrue((root / "outputs/_runs/r/summary.json").exists())


if __name__ == "__main__":
    unittest.main()
