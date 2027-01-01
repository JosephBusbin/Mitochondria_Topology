"""Distances follow the cell, objects get the right place, and movement the right sign."""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

import helpers  # noqa: F401
import stage5b_profile as s5

VOXEL = (1.0, 0.5, 0.5)


def divide(cell):
    return s5.divide_cell(cell, s5.bridge_gaps(cell, VOXEL)[0], VOXEL)


def bent_cell():
    """A body at the top left, a process down, around the corner, and up again next to the body."""
    cell, body = np.zeros((3, 40, 40), bool), np.zeros((3, 40, 40), bool)
    body[1, 5:8, 5:8] = True
    cell[1, 5:8, 5:8] = cell[1, 8:30, 6:8] = cell[1, 28:30, 7:16] = cell[1, 8:28, 14:16] = True
    return cell, body


class TestDistance(unittest.TestCase):
    def test_it_follows_the_bends(self):
        cell, body = bent_cell()
        distance = s5.distance_inside(cell, body, VOXEL)
        self.assertGreater(distance[1, 9, 15], 18)              # in a straight line it is 4 um
        self.assertEqual(distance[body].max(), 0)

    def test_parts_that_do_not_touch_the_body(self):
        cell, body = bent_cell()
        cell[1, 35:38, 30:35] = True
        self.assertEqual(s5.distance_inside(cell, body, VOXEL)[1, 36, 32], 0)
        self.assertEqual(s5.distance_inside(body | (np.arange(40) > 30), body, VOXEL).max(), 0)

    def test_a_cell_that_is_all_body(self):
        cell, body = bent_cell()
        self.assertEqual(s5.distance_inside(body, body, VOXEL).max(), 0)


class TestGaps(unittest.TestCase):
    def setUp(self):
        """A cell body and a process in two pieces (5 um apart), and the same cell without the gap."""
        z, y, x = np.ogrid[:13, :160, :40]
        self.whole = ((z - 6) ** 2 * 4 + (y - 20) ** 2 + (x - 20) ** 2 <= 14 ** 2) | ((np.abs(z - 6) <= 1) & (y > 20) & (y < 150) & (np.abs(x - 20) <= 2))
        self.pieces = self.whole.copy()
        self.pieces[:, 80:90] = False

    def test_the_distance_goes_on_behind_a_gap(self):
        whole, pieces = (divide(cell) for cell in (self.whole, self.pieces))
        self.assertAlmostEqual(pieces[2][6, 140, 20], whole[2][6, 140, 20], delta=1.0)
        self.assertEqual([part[1][6, 100, 20] for part in (whole, pieces)], [s5.BASAL] * 2)
        self.assertEqual(pieces[1][6, 145, 20], s5.ENDFOOT)

    def test_the_bridge_is_not_part_of_the_cell(self):
        body, compartment, distance = divide(self.pieces)
        self.assertEqual((compartment[~self.pieces].max(), distance[~self.pieces].max(), body[~self.pieces].any()), (s5.OUTSIDE, 0, False))

    def test_every_piece_is_joined_to_the_nearest_one(self):
        cell = np.zeros((5, 20, 90), bool)
        for x in (0, 30, 60):                                   # three pieces in a row, 10 um apart
            cell[2, 8:12, x:x + 10] = True
        bridged, gaps_um = s5.bridge_gaps(cell, VOXEL)
        self.assertEqual(len(gaps_um), 2)
        np.testing.assert_allclose(gaps_um, 10.5)
        self.assertEqual(s5.ndimage.label(bridged)[1], 1)

    def test_a_slanted_bridge_connects_even_with_thick_slices(self):
        cell = np.zeros((8, 40, 40), bool)
        cell[0:2, 2:8, 2:8] = cell[6:8, 30:38, 30:38] = True
        for voxel_um in (VOXEL, (2.0, 0.18, 0.18)):
            self.assertEqual(s5.ndimage.label(s5.bridge_gaps(cell, voxel_um)[0])[1], 1)

    def test_one_piece_stays_as_it_is(self):
        bridged, gaps_um = s5.bridge_gaps(self.whole, VOXEL)
        self.assertTrue(np.array_equal(bridged, self.whole) and gaps_um == [])


class TestCompartments(unittest.TestCase):
    def test_a_round_cell_with_two_processes(self):
        z, y, x = np.ogrid[:13, :160, :60]
        # A small body: around a larger one, a shell remains that joins both processes into one
        cell = ((z - 6) ** 2 * 4 + (y - 60) ** 2 + (x - 30) ** 2 <= 6 ** 2) | ((np.abs(z - 6) <= 1) & (y > 10) & (y < 150) & (np.abs(x - 30) <= 2))
        body, compartment, distance = divide(cell)
        self.assertEqual(compartment[6, 60, 30], s5.BODY)
        self.assertEqual(compartment[6, 25, 30], s5.APICAL)
        self.assertEqual(compartment[6, 100, 30], s5.BASAL)
        self.assertEqual(compartment[6, 148, 30], s5.ENDFOOT)
        self.assertEqual(compartment[6, 0, 0], s5.OUTSIDE)
        self.assertAlmostEqual(distance[6, 140, 30] - distance[6, 120, 30], 10, delta=0.3)
        self.assertEqual(distance[body].max(), 0)

    def test_a_short_stub_is_part_of_the_body(self):
        z, y, x = np.ogrid[:13, :80, :60]
        cell = ((z - 6) ** 2 * 4 + (y - 40) ** 2 + (x - 30) ** 2 <= 14 ** 2) | ((np.abs(z - 6) <= 1) & (y > 40) & (y < 60) & (np.abs(x - 30) <= 2))
        self.assertEqual(set(np.unique(divide(cell)[1])), {s5.OUTSIDE, s5.BODY})


class TestTables(unittest.TestCase):
    def test_no_rows_replace_an_older_table(self):
        path = Path(tempfile.mkdtemp()) / "t.csv"
        s5.write_table(path, [{"a": 1}])
        s5.write_table(path, [])
        self.assertEqual(s5.read_table(path), [])


class TestObjects(unittest.TestCase):
    def setUp(self):
        self.cell = np.zeros((3, 40, 40), bool)
        self.cell[:, 5:35, 5:20] = True
        body = np.zeros_like(self.cell)
        body[:, 5:15, 5:20] = True
        self.distance = s5.distance_inside(self.cell, body, VOXEL)
        self.compartment = np.where(body, s5.BODY, np.where(self.cell, s5.BASAL, s5.OUTSIDE))

    def test_place(self):
        labels = np.zeros((1, 3, 40, 40), np.uint16)
        labels[0, 1, 25:27, 10:12] = 1                          # inside
        labels[0, 1, 25:27, 20:22] = 2                          # just outside: belongs to the cell
        labels[0, 1, 25:27, 32:34] = 3                          # far outside
        objects = s5.measure_objects(labels, VOXEL, self.cell, self.compartment, self.distance, 1.5)
        self.assertEqual([objects[0, n]["compartment_name"] for n in (1, 2, 3)], ["basal_process", "basal_process", "outside_cell"])
        self.assertGreater(objects[0, 2]["geodesic_soma_dist_um"], 0)
        self.assertTrue(math.isnan(objects[0, 3]["geodesic_soma_dist_um"]))
        self.assertEqual(objects[0, 1]["volume_um3"], 1.0)

    def test_shape(self):
        self.assertEqual([s5.shape_class(*a) for a in ((5, 0.5), (5, 1.0), (30, 2.0), (30, 3.0), (25, 3.0))],
                         ["punctus", "rod", "rod", "network", "rod"])
        line = np.array([[0, 0, n] for n in range(9)])
        centre, length = s5.centre_and_length(line, VOXEL)
        self.assertEqual((list(centre), length), ([0, 0, 4], 4.0))

    def test_volumes_add_up(self):
        labels = np.zeros((2, 3, 40, 40), np.uint16)
        labels[0, 1, 25:27, 10:12] = 1
        rows = s5.volumes_along_process(labels, self.cell, self.distance, VOXEL)
        self.assertAlmostEqual(sum(r["cytoplasm_volume_um3"] for r in rows), self.cell.sum() * 0.25, places=2)
        self.assertAlmostEqual(sum(r["mean_mito_volume_um3"] for r in rows), 0.5, places=3)   # 1 um3 in one of two frames


class TestMovement(unittest.TestCase):
    def test_sign_and_size(self):
        places = [1.0, 3.0, 2.0, 2.1, math.nan]
        spots = [{"ID": str(n), "FRAME": str(n), "geodesic_soma_dist_um": d} for n, d in enumerate(places)]
        links = [{"SPOT_SOURCE_ID": str(n), "SPOT_TARGET_ID": str(n + 1)} for n in range(4)]
        s5.add_movement(spots, links, 10.0)
        self.assertEqual([s["transport_state"] for s in spots],
                         ["STATIONARY_DOCKED", "ANTEROGRADE_DISTAL", "RETROGRADE_PROXIMAL", "STATIONARY_DOCKED", "OUTSIDE_CELL"])
        self.assertEqual(spots[1]["signed_geodesic_velocity_um_s"], 0.2)

    def test_centre_line(self):
        cell, body = bent_cell()
        path = Path(tempfile.mkdtemp()) / "a.swc"
        s5.write_centre_line(path, "m", cell, body, s5.distance_inside(cell, body, VOXEL), VOXEL)
        points = [line.split() for line in path.read_text().splitlines() if not line.startswith("#")]
        self.assertGreater(len(points), 15)
        self.assertEqual((points[0][1], points[0][6]), ("1", "-1"))
        self.assertTrue(all(int(p[6]) < int(p[0]) for p in points[1:]))     # every point is joined to an earlier one


if __name__ == "__main__":
    unittest.main()
