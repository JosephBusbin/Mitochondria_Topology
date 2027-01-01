"""Movement, alignment jumps and the pictures of a finished run."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import helpers  # noqa: F401
import check_pictures as cp
import describe_run as dr
import drawing


def spots(paths):
    """{track: [(x, y, distance from the cell body), ...]}, one place per frame."""
    return pd.DataFrame([{"TRACK_ID": track, "FRAME": t, "POSITION_X": x, "POSITION_Y": y, "geodesic_soma_dist_um": d}
                         for track, places in paths.items() for t, (x, y, d) in enumerate(places)])


class TestMovement(unittest.TestCase):
    def test_leftover_drift_is_taken_out(self):
        """Six objects shift together by 1 um per minute; one moves another 3 um."""
        paths = {n: [(n + t, 0.0, 5.0) for t in range(3)] for n in range(6)}
        paths[6] = [(4.0 * t, 0.0, 5.0 + 3 * t) for t in range(3)]
        steps, seconds = dr.steps_of_tracks(spots(paths), 60.0)
        self.assertEqual(seconds, 60.0)
        moved = steps.groupby("track").r.mean()
        np.testing.assert_allclose(moved[:6], 0, atol=1e-9)
        self.assertAlmostEqual(moved[6], 3.0)
        self.assertEqual(steps[steps.moving].track.unique().tolist(), [6])

    def test_the_step_must_be_about_a_minute(self):
        path = spots({0: [(0, 0, 1)] * 5})
        self.assertIsNone(dr.steps_of_tracks(path, 100.0)[0])
        self.assertEqual(dr.steps_of_tracks(path, 25.0)[1], 50.0)

    def test_direction_needs_enough_steps(self):
        away = {n: [(0.0, 5.0 * t, 5.0 * t) for t in range(4)] for n in range(4)}            # too few objects to correct for drift
        self.assertTrue(np.isnan(dr.movement(spots(away), 60.0)[3]))
        longer = {n: [(0.0, 5.0 * t, 5.0 * t) for t in range(9)] for n in range(4)}
        self.assertEqual(dr.movement(spots(longer), 60.0)[3], 100.0)

    def test_steps_into_and_out_of_the_body_count(self):
        """Only steps with both ends in the cell body are left out."""
        paths = {n: [(0.0, 5.0 * (t % 2), 5.0 * (t % 2)) for t in range(9)] for n in range(4)}
        self.assertEqual(dr.movement(spots(paths), 60.0)[3], 50.0)

    def test_a_jump_is_counted_and_a_steady_drift_is_not(self):
        path = Path(tempfile.mkdtemp()) / "d.csv"
        drift = np.column_stack([np.arange(12) * 0.5, np.zeros(12), np.zeros(12)])
        pd.DataFrame(drift, columns=["dx_um", "dy_um", "dz_um"]).to_csv(path)
        self.assertEqual(dr.alignment_jumps(path), 0)
        drift[6, 1] = 4
        pd.DataFrame(drift, columns=["dx_um", "dy_um", "dz_um"]).to_csv(path)
        self.assertEqual(dr.alignment_jumps(path), 1)


class TestTables(unittest.TestCase):
    """A small finished run with three recordings, and what is known about them."""

    def setUp(self):
        self.folder = folder = Path(tempfile.mkdtemp())
        self.movies = movies = ["reviewed", "chosen", "dropped"]
        pd.DataFrame({"movie_id": movies, "excluded": "", "main_set": ["y", "n", "y"], "stage5_done": "y", "protocol": "dt60_dz1.0", "size_t": 3,
                      "mean_objects_per_frame": 1, "final_dir": str(folder)}).to_csv(folder / "qc_dashboard.csv", index=False)
        pd.concat([spots({0: [(0, 0, 1)] * 3}).assign(movie_id=m, volume_um3=1.0, branch_length_um=2.0, morphology_class="rod") for m in movies]
                  ).to_csv(folder / "all_spots_profiled.csv", index=False)
        pd.DataFrame({"movie_id": movies, "mean_mito_volume_um3": 1.0}).to_csv(folder / "all_process_profiles.csv", index=False)
        for m in movies:
            pd.DataFrame(np.zeros((3, 3)), columns=["dx_um", "dy_um", "dz_um"]).to_csv(folder / f"{m}_drift_shifts.csv")

    def conditions(self, **columns):
        table = pd.DataFrame({"movie_id": self.movies, "number": [1, 2, 3]})
        for column in ("group", "day", "outline", "cell_body", "same_cell", "copy_of", "main_set", "note"):
            table[column] = columns.get(column, "")
        table.to_csv(self.folder / "conditions.csv", index=False)
        return self.folder / "conditions.csv"

    def describe(self, **columns):
        arguments = ["", "--results", str(self.folder), "--conditions", str(self.conditions(**columns)), "--out-dir", str(self.folder / "out")]
        with mock.patch("sys.argv", arguments), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(dr.main(), 0)
        return sorted(file.name for file in (self.folder / "out").iterdir())

    def test_a_decision_in_the_conditions_goes_before_the_review(self):
        table = dr.measure_recordings(self.folder, self.conditions(main_set=["", "y", "n"]))[0]
        self.assertEqual(dict(zip(table.movie_id, table.main_set)), {"reviewed": "y", "chosen": "y", "dropped": "n"})

    def test_the_groups_come_from_the_table(self):
        files = self.describe(group=["treated", "other", "control"], outline="whole_cell", cell_body="right")
        self.assertIn("exploratory.png", files)
        self.assertEqual(pd.read_csv(self.folder / "out/exploratory.csv").set.unique().tolist(), ["treated", "control"])

    def test_without_groups_and_whole_cells_there_are_fewer_files(self):
        self.assertEqual(self.describe(), ["per_movie.csv", "summary.csv", "whole_set.png"])


class TestCheckForm(unittest.TestCase):
    def form(self, numbers):
        folder = Path(tempfile.mkdtemp())
        cp.write_page(folder, "run", [{"movie_id": "a", "cohort": "c"}, {"movie_id": "b", "cohort": "c"}], {}, numbers)
        return pd.read_csv(folder / "visual_check.csv").number.tolist()

    def test_recordings_keep_their_known_numbers(self):
        self.assertEqual(self.form({"a": "44", "b": "16"}), [44, 16])

    def test_new_recordings_are_counted_through(self):
        self.assertEqual(self.form({"a": "44"}), [1, 2])

    def test_the_page_names_only_outlines_that_are_drawn(self):
        for drawn in (True, False):
            folder = Path(tempfile.mkdtemp())
            cp.write_page(folder, "run", [{"movie_id": "a", "cohort": "c"}], {}, {}, earlier_drawn=drawn)
            self.assertEqual("red" in (folder / "START_HERE.md").read_text(), drawn)


class TestDrawing(unittest.TestCase):
    def test_ticks(self):
        self.assertEqual(drawing.ticks(4.3).tolist(), [0, 1, 2, 3, 4, 5])
        self.assertGreater(drawing.ticks(0)[-1], 0)          # all values 0: there is still an axis

    def test_dots_do_not_overlap(self):
        dots = drawing.spread_dots([1, 1, 1, 1.1, 5], 10, 6)
        for i, (x, y) in enumerate(dots):
            for a, b in dots[:i]:
                self.assertGreaterEqual((x - a) ** 2 + (y - b) ** 2, 144)

    def test_seen_from_above_the_brightest_label_wins(self):
        image, labels = np.zeros((3, 1, 2), np.uint16), np.zeros((3, 1, 2), np.uint16)
        image[:, 0, 0], labels[:, 0, 0] = [5, 9, 99], [1, 2, 0]                              # the brightest voxel has no label
        self.assertEqual(cp.labels_from_above(image, labels).tolist(), [[2, 0]])

    def test_enlarging_keeps_labels(self):
        self.assertEqual(cp.enlarge(np.array([[1, 7]]), (4, 2)).tolist(), [[1, 1, 7, 7]] * 2)


if __name__ == "__main__":
    unittest.main()
