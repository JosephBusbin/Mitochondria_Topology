"""The cell's outline, pieces chosen by eye, and the cut."""
import unittest
from unittest import mock

import numpy as np

import helpers  # noqa: F401
import cell_mask as cm

VOXEL = (1.0, 0.5, 0.5)


def field():
    """A large block, a smaller one, and a speck, on noise."""
    image = np.random.default_rng(0).normal(100, 5, (12, 60, 120)).astype(np.float32)
    image[2:10, 10:50, 10:50] = 3000
    image[3:9, 15:45, 70:100] = 3000
    image[5:6, 55:57, 110:112] = 3000
    return image


@mock.patch.object(cm, "GLOW_XY_UM", 0)
class TestPieces(unittest.TestCase):
    def setUp(self):
        with mock.patch.object(cm, "GLOW_XY_UM", 0):
            pieces, _ = cm.find_pieces(field(), VOXEL, False)
        self.volumes = np.bincount(pieces.ravel()) * 0.25
        self.first, self.second = pieces[5, 30, 30], pieces[5, 30, 85]

    def find(self, **choice):
        return cm.find_cell(field(), VOXEL, False, **choice)

    def test_the_largest_piece_is_kept_and_all_are_counted(self):
        mask, report = self.find()
        self.assertTrue(mask[5, 30, 30] and not mask[5, 30, 85])
        self.assertEqual(report["n_cell_components"], 2)
        self.assertGreaterEqual(report["n_raw_components"], 3)
        self.assertGreater(report["kept_fraction_of_cell_components"], 0.5)

    def test_join(self):
        um3 = float(self.volumes[self.second])
        mask, report = self.find(join={self.second: um3})
        self.assertTrue(mask[5, 30, 30] and mask[5, 30, 85])
        self.assertEqual(report["joined_pieces"], {str(self.second): um3})

    def test_keep_another_one(self):
        um3 = float(self.volumes[self.second])
        mask, report = self.find(keep={self.second: um3})
        self.assertTrue(mask[5, 30, 85] and not mask[5, 30, 30])
        self.assertAlmostEqual(report["kept_fraction_of_cell_components"], um3 / (um3 + self.volumes[self.first]), places=3)

    def test_a_choice_that_no_longer_fits_is_refused(self):
        um3 = float(self.volumes[self.second])
        for wrong in ({self.second: um3 * 1.2}, {999: um3}, {self.first: float(self.volumes[self.first])}):
            with self.assertRaisesRegex(ValueError, "join_pieces"):
                self.find(join=wrong)
        with self.assertRaisesRegex(ValueError, "one piece"):
            self.find(keep={self.second: um3, 999: 1.0})

    def test_holes_are_filled(self):
        image = field()
        image[5:7, 25:30, 25:30] = 100
        with mock.patch.object(cm, "CELL_SMOOTHING_PX", (0.1, 0.1, 0.1)):
            self.assertTrue(cm.find_cell(image, VOXEL, False)[0][5, 27, 27])


class TestRest(unittest.TestCase):
    def test_a_wider_closing_joins_mitochondria(self):
        image = np.zeros((8, 40, 120), np.float32)
        image[2:6, 15:25, 10:40] = image[2:6, 15:25, 52:80] = 1000      # 6 um apart
        for um, count in ((0.5, 2), (6.0, 1)):
            with mock.patch.object(cm, "MITO_CLOSING_UM", um):
                self.assertEqual(cm.find_pieces(image, VOXEL, True)[1], count, um)

    def test_a_cell_at_the_border_is_not_eaten_by_the_closing(self):
        bright = np.zeros((8, 40, 40), bool)
        bright[:3, :10, :10] = True
        self.assertTrue(cm.close_gaps(bright, np.array(VOXEL))[:3, :10, :10].all())

    def test_broken_up(self):
        self.assertTrue(cm.is_broken_up({"n_cell_components": 6, "kept_fraction_of_cell_components": 0.42}))
        self.assertFalse(cm.is_broken_up({"n_cell_components": 2, "kept_fraction_of_cell_components": 0.42}))
        self.assertFalse(cm.is_broken_up({"n_cell_components": 6, "kept_fraction_of_cell_components": 0.82}))

    def test_crop(self):
        mask = np.zeros((20, 100, 100), bool)
        mask[10, 50, 5] = True
        self.assertEqual(cm.crop_box(mask, VOXEL), (slice(8, 13), slice(40, 61), slice(0, 16)))
        self.assertEqual(cm.crop_box(mask & False, VOXEL), (slice(0, 20), slice(0, 100), slice(0, 100)))


if __name__ == "__main__":
    unittest.main()
