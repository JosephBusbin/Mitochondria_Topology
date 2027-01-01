"""compare_outlines.py: the measures for outlines."""
import unittest

import numpy as np

import helpers  # noqa: F401
import compare_outlines as co
import outlines


def block(x, half=3):
    image = np.zeros((5, 30, 40), np.int32)
    image[1:4, 15 - half:16 + half, x - half:x + half + 1] = 1
    return image


class CompareOutlinesTest(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual(co.compare_shapes(block(10) > 0, block(10) > 0), (1, 1, 0))
        volume, overlap, spill = co.compare_shapes(block(10, 1) > 0, block(10) > 0)
        self.assertAlmostEqual(volume, 9 / 49)
        self.assertAlmostEqual(overlap, 2 * 9 / 58)
        self.assertEqual(spill, 0)
        self.assertGreater(co.compare_shapes(block(10, 6) > 0, block(10) > 0)[2], 0.4)

    def test_each_mitochondrion_counts_once(self):
        cores = block(9, 1) + 2 * block(12, 0) + 3 * block(30, 1)
        self.assertEqual(co.on_mitochondria(cores, 7 * block(10)), ([(1, 7)], [3]))

    def test_settings_are_put_back(self):
        usual = outlines.LOWER_CUT
        raw = np.full((5, 30, 40), 110, np.float32) + 100 * block(20)
        scene = outlines.Scene(raw, np.ones(raw.shape, bool), block(20, 1), np.array([1.0, 0.2, 0.2]), np.zeros(raw.shape, np.float32))
        drawn = co.draw_all(scene)
        self.assertEqual(outlines.LOWER_CUT, usual)
        self.assertEqual(list(drawn), list(co.VARIANTS))
        np.testing.assert_array_equal(drawn["core"], scene.cores)
        alone = co.draw_all(scene._replace(cell=block(20, 0) > 0, cores=block(20, 0), seen=np.zeros(1)))      # 0.12 um3, and no space to grow
        self.assertEqual({name for name, labels in alone.items() if not labels.any()}, {"majority"})

    def test_removed_objects_do_not_count(self):
        labels = block(10) + 3 * block(30)          # number 2 was removed
        self.assertEqual(co.kept(labels, 3).tolist(), [True, False, True])
        places = co.places_of(labels, 3)
        self.assertEqual(places[[0, 2], 2].tolist(), [10, 30])
        self.assertTrue(np.isnan(places[1]).all())


if __name__ == "__main__":
    unittest.main()
