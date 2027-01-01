"""s2_recording.py and Stage 4 with METHOD = "S2" on the small made-up recording of test_count_objects.py."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import SCRIPTS, install_fake_ilastik
import fingerprints
import s2_recording
import stage4_segment as s4
from matching import centres
from recording import Recording
from test_count_objects import CROP, FRAMES, PLACES, SIZE, make_recording
from tiff_io import read_tiff, write_tiff

VOXEL_UM = np.array([1.0, 0.2, 0.2])
SHAPE = (FRAMES, 6, 60, 60)


class S2RecordingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.folder = Path(temporary.name)
        make_recording(cls.folder)
        cls.work = cls.folder / "work/m"

    def set_drift(self, drift):
        (self.work / "m_drift_shifts.csv").write_text("frame,dx_px,dy_px,dz_px\n" + "".join(f"{t},{x},{y},{z}\n" for t, (z, y, x) in enumerate(drift)))

    def assert_on_the_places(self, labels, rest):
        for t, frame in enumerate(labels):
            found = (centres(frame.astype(int)) + CROP + rest[t]) * VOXEL_UM
            for place in np.array(PLACES) * VOXEL_UM:
                self.assertLess(np.abs(found - place).max(1).min(), 0.3, (t, found))

    def test_labels_lie_on_the_aligned_images(self):
        self.set_drift([(0, -t, 0) for t in range(FRAMES)])
        labels, rest = s2_recording.find_objects(self.folder / "m.ome.tif", self.work, np.zeros(SHAPE, np.float32))
        self.assertEqual((labels.shape, labels.dtype), (SHAPE, np.uint16))
        self.assertEqual({len(np.unique(frame)) - 1 - frame.max() for frame in labels}, {0})      # no gaps in the numbers
        self.assertEqual(np.median([frame.max() for frame in labels]), 4)
        self.assertEqual(np.abs(rest).max(), 0)
        self.assert_on_the_places(labels, rest)

    def test_shifts_between_voxels_are_handed_on(self):
        """The objects still rest once the rest is added."""
        self.set_drift([(0.4 * (t % 2), -t - 0.3 * (t % 2), 0) for t in range(FRAMES)])
        labels, rest = s2_recording.find_objects(self.folder / "m.ome.tif", self.work, np.zeros(SHAPE, np.float32))
        self.assertLessEqual(np.abs(rest).max(), 0.5)
        for t in (0, 1):
            np.testing.assert_allclose(rest[t], np.array((0.4, -0.3, 0)) * t, atol=1e-6)

    def test_there_and_back(self):
        """Also where a part of the cell has left the image."""
        self.set_drift([(0, 0, 0), (1.3, -2.6, 40)] + [(0, 0, 0)] * (FRAMES - 2))
        recording = Recording(self.folder / "m.ome.tif", self.work)
        volume = np.random.default_rng(1).integers(1, 99, SHAPE[1:])
        whole = np.ones((10, 120, 120), int)
        for t in (0, 1):
            raw = recording.onto_raw(volume, t, whole.shape)
            inside = recording.from_raw(whole, (0, 0, 0), t) > 0
            np.testing.assert_array_equal(recording.from_raw(raw, (0, 0, 0), t), np.where(inside, volume, 0))
            np.testing.assert_array_equal(recording.from_raw(raw[1:, 5:], (1, 5, 0), t), np.where(inside, volume, 0))
        self.assertFalse(inside.all())

    def test_seen_in_a_neighbouring_frame(self):
        """Close enough, before or after. The first and the last frame have one neighbour only."""
        here, there, gone = [0.0, 5, 5], [0.0, 5.3, 5], [0.0, 20, 20]
        seen = s2_recording.seen_beside([np.array([here]), np.array([there, gone]), np.zeros((0, 3)), np.array([gone])], np.zeros(4, bool))
        self.assertEqual([s.tolist() for s in seen], [[1], [0.5, 0], [], [0]])
        self.assertEqual(s2_recording.seen_beside([np.array([here])], [False]), [None])

    def test_neighbours_across_a_jump_do_not_count(self):
        """Where the alignment failed nothing is found again, which says nothing about the objects."""
        here, gone = np.array([[0.0, 5, 5]]), np.array([[0.0, 50, 50]])
        seen = s2_recording.seen_beside([here, here, gone, here], np.array([False, False, True, False]))
        self.assertEqual([None if s is None else s.tolist() for s in seen], [[1], [1], None, None])

    def test_stage_4(self):
        self.set_drift([(0, -t, 0) for t in range(FRAMES)])
        size = {"dx_um": 0.2, "dy_um": 0.2, "dz_um": 1.0, "dt_s": 30.0}
        write_tiff(self.work / "m_mito_norm.tif", np.zeros(SHAPE, np.uint16), size)
        record = json.loads((self.work / "m_provenance.json").read_text())
        (self.work / "m_provenance.json").write_text(json.dumps({**record, "input_path": str(self.folder / "m.ome.tif")}))
        config = self.folder / "c.yaml"
        config.write_text("paths:\n" + "".join(f"  {k}: {v}\n" for k, v in install_fake_ilastik(self.folder, s4.CLASSIFIER).items())
                          + "overrides:\n  stage4_segment:\n    METHOD: S2\n  outlines:\n    SMALL_UM3: 0.4\n")
        run = subprocess.run([sys.executable, SCRIPTS / "stage4_segment.py", "--config", config, "--movie-id", "m", "--work-dir", self.work], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        labels, _ = read_tiff(self.work / "m_mito_labels.tif", axes="TZYX")
        self.assertEqual((labels.shape, np.median([frame.max() for frame in labels])), (SHAPE, 4))
        record = json.loads((self.work / "m_provenance.json").read_text())
        self.assertEqual((record["settings"]["stage4_segment"]["METHOD"], record["settings"]["outlines"]["SMALL_UM3"], record["settings"]["s2"]["CUT"]), ("S2", 0.4, 0.7))
        self.assertEqual(np.shape(record["stage4_segmentation_metrics"]["rest_zyx_px"]), (FRAMES, 3))

    def test_a_change_of_s2_makes_stage_4_run_again(self):
        self.assertLessEqual({"s2.py", "outlines.py", "recording.py", "s2_recording.py", "merge_tree.py", "matching.py"}, set(fingerprints.files_of_stage(4)))
        self.assertNotIn("s2.py", fingerprints.files_of_stage(5))


if __name__ == "__main__":
    unittest.main()
