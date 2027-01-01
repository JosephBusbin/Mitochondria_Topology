"""outlines.py: does an outline take in the whole mitochondrion, and nothing else?"""
import unittest
from unittest import mock

import numpy as np
from scipy import ndimage

import helpers  # noqa: F401
import outlines
import s2

VOXEL_UM = np.array([1.0, 0.2, 0.2])
SHAPE = (9, 90, 90)


def rod(middle, half, height=300.0):
    """A block of light with blurred edges, and its true shape."""
    image = np.zeros(SHAPE, np.float32)
    image[tuple(slice(m - h, m + h + 1) for m, h in zip(middle, half))] = 1
    light = ndimage.gaussian_filter(image, (0.6, 1.2, 1.2))
    return light / light.max() * height, light >= light.max() / 2


def scene(*rods, noise=True, probability=None):
    random = np.random.default_rng(3)
    light = 20 + sum((light for light, _ in rods), np.zeros(SHAPE, np.float32))
    counts = random.poisson(light / s2.CAMERA_GAIN) * s2.CAMERA_GAIN if noise else light
    raw = (s2.CAMERA_ZERO + 8 + counts).astype(np.float32)
    cell = np.zeros(SHAPE, bool)
    cell[1:-1, 8:-8, 8:-8] = True
    image = s2.clean_image(raw, VOXEL_UM[2])
    peaks = np.array([np.unravel_index(np.where(shape & cell, image, -np.inf).argmax(), SHAPE) for _, shape in rods])
    return outlines.Scene(raw, cell, s2.grow_objects(image, cell, peaks), VOXEL_UM, probability)


def truth(*rods):
    return np.clip(sum((shape.astype(np.float32) for _, shape in rods)), 0, 0.9)


class OutlinesTest(unittest.TestCase):
    def setUp(self):
        self.wide = rod((4, 45, 45), (1, 9, 10))
        self.pair = rod((4, 45, 35), (0, 2, 4)), rod((4, 45, 50), (0, 2, 4), 150.0)

    def every_method(self, *rods):
        here = scene(*rods, probability=truth(*rods))
        return here, {name: outlines.draw(here, name) for name in outlines.METHODS}

    def test_rules_for_all_methods(self):
        """The core stays, one piece, inside the cell, and no object is lost or added."""
        for rods in ((self.wide,), self.pair):
            here, drawn = self.every_method(*rods)
            for name, labels in drawn.items():
                with self.subTest(name):
                    np.testing.assert_array_equal(labels[here.cores > 0], here.cores[here.cores > 0])
                    self.assertFalse(labels[~here.cell].any())
                    self.assertEqual(set(np.unique(labels)), set(np.unique(here.cores)))
                    for n in range(1, labels.max() + 1):
                        self.assertEqual(ndimage.label(labels == n, np.ones((3, 3, 3)))[1], 1)

    def test_a_wide_mitochondrion_is_filled(self):
        here, drawn = self.every_method(self.wide)
        true = self.wide[1]
        self.assertLess((here.cores > 0).sum(), 0.6 * true.sum())           # the fault that these methods are for
        for name in ("halfway", "classifier", "edge", "majority"):
            with self.subTest(name):
                found = drawn[name] > 0
                self.assertGreater(2 * (found & true).sum() / (found.sum() + true.sum()), 0.8)

    def test_neighbours_stay_apart(self):
        _, drawn = self.every_method(*self.pair)
        for name, labels in drawn.items():
            with self.subTest(name):
                for n, (_, true) in enumerate(self.pair, start=1):
                    self.assertLess((labels[true] == 3 - n).mean(), 0.1)

    def test_without_foreground_the_core_stays(self):
        here = scene(self.wide, probability=np.zeros(SHAPE, np.float32))
        np.testing.assert_array_equal(outlines.draw(here, "classifier"), here.cores)

    def test_nothing_to_outline(self):
        here = scene(self.wide)._replace(cores=np.zeros(SHAPE, np.int32), probability=np.zeros(SHAPE, np.float32))
        for name in outlines.METHODS:
            self.assertFalse(outlines.draw(here, name).any())

    def test_majority_with_other_voters(self):
        """More votes needed = smaller outlines, more voters = larger ones."""
        here = scene(*self.pair, probability=truth(*self.pair))
        with mock.patch.multiple(outlines, VOTERS=("halfway", "classifier", "edge", "lower_cut")):
            size = {}
            for votes in (1, 2, 3, 4):
                with mock.patch.object(outlines, "VOTES_NEEDED", votes):
                    size[votes] = outlines.draw(here, "majority") > 0
        for votes in (1, 2, 3):
            self.assertFalse((size[votes + 1] & ~size[votes]).any())
        self.assertLess(size[4].sum(), size[1].sum())
        parts = [outlines.draw(here, name) > 0 for name in ("halfway", "classifier", "edge", "lower_cut")]
        np.testing.assert_array_equal(size[4], np.logical_and.reduce(parts))
        with mock.patch.object(outlines, "VOTERS", ("edge", "lower_cut", "halfway")):
            np.testing.assert_array_equal(outlines.draw(here._replace(probability=None), "majority") > 0, sum(np.int32([parts[0], parts[2], parts[3]])) >= 2)

    def test_small_objects_stay_only_if_both_neighbouring_frames_have_them(self):
        """The size is that of the new outline: 1 and 2 have the same small core, but 1 has a large outline."""
        cores, labels = np.zeros(SHAPE, np.int32), np.zeros(SHAPE, np.int32)
        for n, core, outline in ((1, 1, 4), (2, 1, 1)):                             # half the width in voxels: 0.36 and 3.2 um3
            for image, half in ((cores, core), (labels, outline)):
                image[4, 40 - half:41 + half, 20 * n - half:20 * n + half + 1] = n
        here = scene(self.wide)._replace(cores=cores)
        with mock.patch.object(outlines, "lower_cut", lambda _: labels):
            left = lambda seen: sorted(set(np.unique(outlines.draw(here._replace(seen=seen), "lower_cut"))) - {0})
            self.assertEqual(left(np.array([0, 0])), [1])
            self.assertEqual(left(np.array([0.5, 0.5])), [1])
            self.assertEqual(left(np.array([1, 1])), [1, 2])
            self.assertEqual(left(None), [1, 2])                                    # one frame alone: nothing is known about its neighbours
            with mock.patch.object(outlines, "SMALL_UM3", 0):
                self.assertEqual(left(np.array([0, 0])), [1, 2])


if __name__ == "__main__":
    unittest.main()
