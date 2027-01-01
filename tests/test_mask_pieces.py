"""The pictures for choosing mask pieces."""
import unittest

import numpy as np

import helpers  # noqa: F401
import mask_pieces as mp


class TestPictures(unittest.TestCase):
    def test_the_average_undoes_the_drift(self):
        frame = np.zeros((3, 20, 20), np.uint16)
        frame[1, 8:12, 8:12] = 100
        raw = np.stack([frame, np.roll(frame, 3, axis=2)])[:, None]
        np.testing.assert_allclose(mp.aligned_average(raw, 0, np.array([[0, 0, 0], [0, 0, -3.0]])), frame)

    def test_all_views_have_one_scale(self):
        image, pieces = np.full((10, 20, 60), 100.0), np.zeros((10, 20, 60), int)
        pieces[4:6, 8:12, 5:20], pieces[4:6, 8:12, 40:55] = 1, 2
        image[pieces > 0] = 200
        sheet = mp.three_views(image, pieces, 2, [1], np.array([1.0, 0.5, 0.5]), "t")
        # front 30 x 10 um, side 10 um wide, top 10 um high
        self.assertEqual(sheet.shape[:2], (50 + 40 + 12 + 40, 120 + 12 + 40))


if __name__ == "__main__":
    unittest.main()
