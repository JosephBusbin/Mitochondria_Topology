"""Known drifts must be found, with the right sign, and undone."""
import unittest

import numpy as np
from scipy import ndimage

import helpers  # noqa: F401
import align_frames as af


class TestDrift(unittest.TestCase):
    def test_sign_and_size(self):
        stack = np.zeros((2, 10, 64, 64), np.float32)
        z, y, x = np.ogrid[:10, :64, :64]
        stack[0][(z - 4) ** 2 + (y - 25) ** 2 + (x - 25) ** 2 <= 16] = 5000
        stack[1][(z - 5) ** 2 + (y - 28) ** 2 + (x - 29) ** 2 <= 16] = 5000
        drift = af.find_drift(stack)
        np.testing.assert_allclose(drift, [[0, 0, 0], [-1, -3, -4]], atol=0.6)
        af.undo_drift(stack, drift)
        np.testing.assert_allclose(ndimage.center_of_mass(stack[1]), ndimage.center_of_mass(stack[0]), atol=0.75)

    def test_a_large_total_drift_over_a_fixed_camera_pattern(self):
        rng = np.random.default_rng(3)
        y, x = np.mgrid[:128, :160]
        cell = (((y - 64) / 18) ** 2 + ((x - 50) / 10) ** 2 <= 1) + 0.7 * ((np.abs(y - 64) <= 2) & (x > 50) & (x < 120))
        cell = ndimage.gaussian_filter(cell.astype(np.float32), 1.5)
        pattern = np.tile(rng.normal(0, 6, (1, 160)), (128, 1))
        depth = np.array([0.3, 1, 1, 1, 1, 0.3])[:, None, None]
        stack = np.stack([100 + pattern + 40 * depth * ndimage.shift(cell, (0, 12 * t), order=1) for t in range(5)])
        stack = (stack + rng.normal(0, 2, stack.shape)).astype(np.float32)
        drift = af.find_drift(stack)
        np.testing.assert_allclose(drift[:, 2], [-12 * t for t in range(5)], atol=1)
        np.testing.assert_allclose(drift[:, :2], 0, atol=1)

    def test_share_of_the_cell_in_view(self):
        mask = np.zeros((4, 10, 20), bool)
        mask[1:3, 2:8, 10:20] = True
        drift = np.array([[0, 0, 0], [0, 0, 14.6], [0, 0, -5], [2, 0, 0], [0, -30, 0]])   # +14.6: this frame had moved 15 px to the left
        self.assertEqual(list(af.share_in_view(mask, drift)), [1, 0.5, 0.5, 0.5, 0])
        self.assertEqual(list(af.share_in_view(np.zeros_like(mask), drift[:1])), [0])

    def test_no_step_is_larger_than_allowed(self):
        rng = np.random.default_rng(0)
        pictures = [ndimage.gaussian_filter(rng.random((64, 64)), 2).astype(np.float32) for _ in range(6)]   # nothing in common
        steps = np.abs(np.diff(af.follow(pictures, 3), axis=0))
        self.assertLessEqual(steps.max(), 3 + 1e-4)


if __name__ == "__main__":
    unittest.main()
