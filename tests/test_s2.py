"""merge_tree.py and s2.py: which peaks are found, which are kept, and how the objects are cut."""
import unittest

import numpy as np
from scipy import ndimage

import helpers  # noqa: F401
import s2
from merge_tree import find_peaks

VOXEL_UM = np.array([1.0, 0.2, 0.2])


def blobs(shape, *places, height=400.0, size=(0.7, 1.5, 1.5)):
    image = np.zeros(shape, np.float32)
    for place in places:
        image[place] = 1
    image = ndimage.gaussian_filter(image, size)
    return image / image.max() * height if places else image


def camera(light, random):
    """Counts of this light (in counts above the background)."""
    return (s2.CAMERA_ZERO + 8 + s2.CAMERA_GAIN * random.poisson((light + 20) / s2.CAMERA_GAIN)).astype(np.float32)


class MergeTreeTest(unittest.TestCase):
    def line(self, *values, region=None):
        image = np.array(values, float).reshape(1, 1, -1)
        peaks = find_peaks(image, np.ones(image.shape, bool) if region is None else np.array(region, bool).reshape(image.shape))
        return peaks.place[:, 2].tolist(), peaks.top.tolist(), peaks.saddle.tolist()

    def test_the_lower_peak_ends_at_the_saddle(self):
        self.assertEqual(self.line(0, 5, 2, 9, 1), ([3, 1], [9, 5], [-np.inf, 2]))

    def test_three_peaks(self):
        self.assertEqual(self.line(7, 3, 5, 1, 9), ([4, 0, 2], [9, 7, 5], [-np.inf, 1, 3]))

    def test_nothing_connects_outside_the_region(self):
        self.assertEqual(self.line(5, 2, 9, region=(1, 0, 1)), ([2, 0], [9, 5], [-np.inf, -np.inf]))

    def test_a_plateau_is_one_peak(self):
        self.assertEqual(self.line(1, 4, 4, 1), ([1], [4], [-np.inf]))

    def test_corners_connect(self):
        image = np.zeros((2, 2, 2))
        image[0, 0, 0], image[1, 1, 1] = 3, 2
        self.assertEqual(len(find_peaks(image, image > 0).top), 1)

    def test_same_as_lowering_the_water_step_by_step(self):
        """The number of islands at any level must be the number of peaks above it that have not ended yet."""
        image = ndimage.gaussian_filter(np.random.default_rng(2).normal(size=(6, 20, 20)), 1)
        peaks = find_peaks(image, np.ones(image.shape, bool))
        for level in np.quantile(image, (0.99, 0.9, 0.7, 0.4)):
            islands = ndimage.label(image > level, np.ones((3, 3, 3)))[1]
            self.assertEqual(((peaks.top > level) & (peaks.saddle <= level)).sum(), islands)


class NoiseTest(unittest.TestCase):
    def test_noise_is_even_after_the_transform(self):
        random = np.random.default_rng(0)
        for light in (5, 50, 2000):
            self.assertAlmostEqual(float(s2.even_noise(s2.CAMERA_ZERO + s2.CAMERA_GAIN * random.poisson(light / s2.CAMERA_GAIN, 200_000)).std()), 1, delta=0.05)

    def test_haze_goes_and_mitochondria_stay(self):
        shape = (5, 80, 80)
        haze = blobs(shape, (2, 40, 40), height=300, size=(2, 14, 14))
        clean = s2.clean_image(s2.CAMERA_ZERO + 20 + haze + blobs(shape, (2, 40, 40)), 0.2)
        self.assertGreater(clean[2, 40, 40], 5)
        self.assertLess(clean[2, 40, 60], 0.5)

    def test_more_noise_peaks_need_a_higher_limit(self):
        noise = s2.Noise(np.sort(np.random.default_rng(0).exponential(1, 5000)), 100_000)
        heights = np.concatenate([np.random.default_rng(1).exponential(1, 500), np.full(20, 30.0)])
        few, many = (s2.lowest_height(heights, noise, voxels) for voxels in (10_000, 100_000))
        self.assertGreater(few, 2)
        self.assertLess(few, many)
        self.assertEqual(s2.lowest_height(np.array([0.1]), noise, 100_000), np.inf)
        self.assertEqual(s2.lowest_height(np.zeros(0), noise, 100_000), np.inf)


class ObjectsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        random, cls.shape = np.random.default_rng(3), (10, 90, 90)
        cls.cell = np.zeros(cls.shape, bool)
        cls.cell[2:8, 25:65, 25:65] = True
        cls.places = [(4, 35, 35), (4, 35, 55), (5, 55, 35), (5, 55, 47)]
        cls.frames = np.stack([camera(blobs(cls.shape, *cls.places), random) for _ in range(6)])
        cls.empty = camera(np.zeros(cls.shape), random)
        cls.noise = s2.measure_noise(cls.frames, [cls.cell] * 6, VOXEL_UM)

    def test_finds_the_mitochondria_and_nothing_else(self):
        labels = s2.find_objects(self.frames[0], self.cell, self.noise, VOXEL_UM)
        self.assertEqual(sorted(labels[place] for place in self.places), [1, 2, 3, 4])
        self.assertEqual(labels.max(), 4)

    def test_noise_alone_gives_almost_nothing(self):
        self.assertLessEqual(s2.find_objects(self.empty, self.cell, self.noise, VOXEL_UM).max(), 1)

    def test_nothing_outside_the_cell(self):
        without = self.cell.copy()
        without[:, :, :45] = False
        labels = s2.find_objects(self.frames[0], without, self.noise, VOXEL_UM)
        self.assertEqual((labels.max(), labels[~without].max()), (2, 0))

    def test_a_dim_neighbour_keeps_its_own_size(self):
        image = blobs((3, 20, 40), (1, 10, 10), size=(0.5, 2, 2)) + 0.2 * blobs((3, 20, 40), (1, 10, 24), size=(0.5, 2, 2))
        labels = s2.grow_objects(image, np.ones(image.shape, bool), np.array([(1, 10, 10), (1, 10, 24)]))
        bright, dim = np.bincount(labels.ravel())[1:]
        self.assertAlmostEqual(bright, dim, delta=3)

    def test_too_little_to_measure_the_noise(self):
        with self.assertRaises(ValueError):
            s2.measure_noise(self.frames[:2], [self.cell] * 2, VOXEL_UM)
        with self.assertRaises(ValueError):
            s2.measure_noise(self.frames, [np.ones(self.shape, bool)] * 6, VOXEL_UM)


if __name__ == "__main__":
    unittest.main()
