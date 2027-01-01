"""The made-up recordings of benchmark.py, and the score."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import helpers  # noqa: F401
import benchmark as bm
from tiff_io import read_tiff

TINY = dict(frames=4, slices=14, height=160, width=200, motile=4, resting=4, pairs=1)


class MoviesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.folder = Path(cls.temporary.name)
        random = np.random.default_rng(0)
        level = np.full((40, 160, 200), 102.0, np.float32)
        background = {"values": np.rint(level + random.normal(0, 2.5, level.shape)).astype(np.float32), "level": level}
        with mock.patch.dict(bm.SIZES, tiny=TINY):
            for look in ("dim", "bright_hazy"):
                bm.make_movie(cls.folder, look, "tiny", look, 1, background)
        cls.truth = {look: json.loads((cls.folder / f"{look}_truth.json").read_text()) for look in ("dim", "bright_hazy")}

    def test_all_looks_of_a_seed_have_the_same_mitochondria(self):
        self.assertEqual(self.truth["dim"]["frames"], self.truth["bright_hazy"]["frames"])

    def test_brightness_follows_the_look(self):
        dim, bright = (read_tiff(self.folder / f"{look}.ome.tif", axes="TCZYX")[0][0, 0] for look in ("dim", "bright_hazy"))
        self.assertGreater(np.percentile(bright, 99.9), 5 * np.percentile(dim, 99.9))
        self.assertLess(np.median(dim), 115)

    def test_two_parts_merge_halfway(self):
        kinds = [[o["kind"] for o in frame] for frame in self.truth["dim"]["frames"]]
        self.assertEqual([(k.count("whole"), k.count("part")) for k in kinds], [(0, 2), (0, 2), (1, 0), (1, 0)])

    def test_mitochondria_lie_where_the_image_is_bright(self):
        image = read_tiff(self.folder / "bright_hazy.ome.tif", axes="TCZYX")[0][0, 0]
        places = np.round(np.array([o["place_um"] for o in self.truth["dim"]["frames"][0]]) / bm.VOXEL_UM).astype(int)
        self.assertGreater(np.median(image[tuple(places.T)]), np.percentile(image, 95))


    def test_true_shapes_lie_on_the_mitochondria(self):
        labels = read_tiff(self.folder / "dim_truth_labels.tif", axes="TZYX")[0]
        for t, frame in enumerate(self.truth["dim"]["frames"]):
            self.assertLessEqual(set(np.unique(labels[t])) - {0}, {o["id"] for o in frame})
        for o in self.truth["dim"]["frames"][0]:
            if (labels[0] == o["id"]).sum() > 20:
                middle = np.argwhere(labels[0] == o["id"]).mean(0) * bm.VOXEL_UM
                self.assertLess(np.linalg.norm(middle - o["place_um"]), 0.8)


class VariedTest(unittest.TestCase):
    def test_a_bent_rod_has_the_same_volume(self):
        straight, bent = (len(bm.rod(4.0, np.array([0.0, 1.0, 0.5]), 0.9, bend)) for bend in (0, 2.0))
        self.assertAlmostEqual(bent / straight, 1, delta=0.12)

    def test_sizes_differ_and_nothing_overlaps(self):
        cell = bm.Cell((14, 160, 200), np.random.default_rng(1))
        objects, _ = bm.place_objects(cell, TINY, np.random.default_rng(1))
        bm.add_crowd(objects, cell, np.random.default_rng(2))
        varied = [o for o in bm.vary_shapes(objects, cell, np.random.default_rng(3)) if o["place"] is not None]
        self.assertGreater(len(varied), 5)
        voxels = np.concatenate([bm.voxels_of(o, cell, 0)[1] for o in varied])
        self.assertEqual(len(np.unique(voxels, axis=0)), len(voxels))
        self.assertGreater(max(o["width"] for o in varied), 1.0)


class ScoreTest(unittest.TestCase):
    def test_score(self):
        frame = [{"id": n, "place_um": place} for n, place in enumerate([(5, 0, 0), (5, 0, 1), (5, 9, 9)], start=1)]
        truth = {"frames": [frame], "touching": [[1, 2]]}
        found = [np.array([(5, 0, 0.1), (5, 9, 9.2), (5, 20, 20)])]
        self.assertEqual(bm.score_movie(truth, found), {"right": 2, "objects": 3, "real": 3, "crowded": 2, "crowded_right": 1, "pairs": 1, "pairs_right": 0})
        self.assertEqual(bm.score_movie(truth, [np.zeros((0, 3))])["right"], 0)


if __name__ == "__main__":
    unittest.main()
