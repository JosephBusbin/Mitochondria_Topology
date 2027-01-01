"""check_ilastik_project.py, with a small made-up project file."""
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import tifffile

from helpers import SCRIPTS                 # noqa: F401  (puts scripts/ into the path)
import check_ilastik_project as cip


class CheckProject(unittest.TestCase):
    def results(self, mito=200, background=400, names=(b"Mitochondria", b"Background"), forest=True, inside=True):
        """{first words of a line: its level}"""
        folder = Path(tempfile.mkdtemp())
        marks = np.zeros((1, 2, 40, 40, 1), np.uint8)
        marks[0, 0].flat[:mito], marks[0, 1].flat[:background] = 1, 2
        mask = np.zeros((6, 60, 60), np.uint8)
        if inside:
            mask[3:5, 10:50, 10:50] = 255
        tifffile.imwrite(folder / "mask.tif", mask)
        with h5py.File(folder / "p.ilp", "w") as f:
            f["ilastikVersion"], f["workflowName"] = b"1.4.2", b"Pixel Classification"
            f["PixelClassification/LabelNames"] = np.array(names)
            f["PixelClassification/FeatureSelections/ComputeIn2d"] = np.ones(3, bool)
            if forest:
                f.create_group("PixelClassification/ClassifierForests")
            f["PixelClassification/LabelSets/labels000/block0000"] = marks
            f["PixelClassification/LabelSets/labels000/block0000"].attrs["blockSlice"] = b"[0:1,3:5,10:50,10:50,0:1]"
            f["Input Data/infos/lane0000/Raw Data/location"] = b"ProjectInternal"
        with h5py.File(folder / "p.ilp") as f:
            return cip.check(f, folder / "mask.tif")

    def failed(self, **changes):
        return [message for level, message in self.results(**changes) if level == "FAIL"]

    def test_good_project(self):
        self.assertEqual({level for level, _ in self.results()}, {"PASS"})

    def test_each_mistake_is_found(self):
        for changes, words in ((dict(mito=31), "31 voxels marked as mitochondria"), (dict(names=(b"Background", b"Mitochondria")), "labels"),
                               (dict(forest=False), "trained classifier"), (dict(inside=False), "0% of the background marks")):
            with self.subTest(words):
                found = self.failed(**changes)
                self.assertEqual(len(found), 1, found)
                self.assertIn(words, found[0])


if __name__ == "__main__":
    unittest.main()
