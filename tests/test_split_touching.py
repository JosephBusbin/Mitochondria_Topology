"""Touching mitochondria are split, single ones are not, and the previous frame keeps the answer steady."""
import unittest
from unittest import mock

import numpy as np
from scipy import ndimage

import helpers  # noqa: F401
import split_touching as st

VOXEL = (1.0, 0.19, 0.19)


def scene(*blocks, shape=(5, 30, 50), level=0.15):
    """Blurred blocks (z, y, x slices, brightness): the image and its foreground."""
    image = np.zeros(shape, np.float32)
    for box, brightness in blocks:
        image[box] = brightness
    image = ndimage.gaussian_filter(image, (0.5, 1.0, 1.0))
    return image > level, image


LEFT, RIGHT = np.s_[1:4, 12:18, 10:20], np.s_[1:4, 12:18, 21:31]
GAP = np.s_[1:4, 13:17, 20:21]


def count(labels):
    return len(np.unique(labels[labels > 0]))


class TestOneFrame(unittest.TestCase):
    def test_touching_spots_are_split_and_a_rod_is_not(self):
        spots = scene((np.s_[2, 18:21, 18:21], 1), (np.s_[2, 18:21, 22:25], 1), shape=(5, 40, 40))
        rod = scene((np.s_[1:4, 18:22, 10:30], 1), shape=(5, 40, 40), level=0.2)
        self.assertEqual(ndimage.label(spots[0])[1], 1)
        self.assertEqual(count(st.split_touching(*spots, VOXEL)), 2)
        self.assertEqual(count(st.split_touching(*rod, VOXEL)), 1)

    def test_every_foreground_voxel_gets_a_number(self):
        foreground, image = scene((LEFT, 1), (RIGHT, 1))
        foreground[0, 0, 0] = True
        labels = st.split_touching(foreground, image, VOXEL)
        np.testing.assert_array_equal(labels > 0, foreground)

    def test_empty_frame(self):
        self.assertEqual(st.split_touching(np.zeros((3, 5, 5), bool), np.zeros((3, 5, 5)), VOXEL).max(), 0)

    def test_the_settings_matter(self):
        foreground, image = scene((np.s_[2, 18:21, 18:21], 1), (np.s_[2, 18:21, 22:25], 1), shape=(5, 40, 40))
        with mock.patch.object(st, "SEED_SPACING_XY_UM", 3.0):
            self.assertEqual(count(st.split_touching(foreground, image, VOXEL)), 1)


class TestWithPreviousFrame(unittest.TestCase):
    def setUp(self):
        self.two = np.zeros((5, 30, 50), np.int32)
        self.two[LEFT], self.two[RIGHT] = 1, 2

    def test_a_pair_stays_apart_while_there_is_a_dark_gap(self):
        frame = scene((LEFT, 1), (RIGHT, 1), (GAP, 0.4))
        with mock.patch.object(st, "SEED_PROMINENCE_UM", 5.0):      # alone, this frame would give one object
            self.assertEqual(count(st.split_touching(*frame, VOXEL)), 1)
            self.assertEqual(count(st.split_touching(*frame, VOXEL, self.two)), 2)

    def test_a_pair_joins_when_the_gap_is_gone(self):
        frame = scene((np.s_[0:5, 10:20, 10:31], 1))      # thick: in a thin rod the dim edges hide that there is no gap
        with mock.patch.object(st, "SEED_PROMINENCE_UM", 5.0):
            self.assertEqual(count(st.split_touching(*frame, VOXEL, self.two)), 1)

    def test_one_object_is_not_split_by_a_weak_second_peak(self):
        foreground, image = scene((np.s_[2, 18:21, 18:21], 1), (np.s_[2, 18:21, 22:25], 1), shape=(5, 40, 40))
        one = foreground.astype(np.int32)
        self.assertEqual(count(st.split_touching(foreground, image, VOXEL)), 2)
        with mock.patch.object(st, "SPLIT_STRICTNESS", 50.0):
            self.assertEqual(count(st.split_touching(foreground, image, VOXEL, one)), 1)


if __name__ == "__main__":
    unittest.main()
