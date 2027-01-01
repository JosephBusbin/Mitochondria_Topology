"""Linking, gaps and the files that tracking writes."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from helpers import SCRIPTS
import stage5a_track as s5
from tiff_io import write_tiff

SIZE = {"dx_um": 0.2, "dy_um": 0.2, "dz_um": 1.0, "dt_s": 10.0}


def movie(*objects, frames=6):
    """Labels from {frame: (y, x)} per object; each object is 3 x 3 pixels, or as large as its third number."""
    labels = np.zeros((frames, 3, 80, 80), np.uint16)
    for number, places in enumerate(objects, start=1):
        for t, (y, x, *width) in places.items():
            w = width[0] if width else 3
            labels[t, 1, y:y + w, x:x + w] = number
    return labels


def track(labels):
    frames = s5.find_spots(labels, (labels > 0) * np.uint16(1000), SIZE)
    links = s5.link_frames(frames)
    links += s5.close_gaps(frames, links)
    return frames, links, s5.build_tracks(frames, links)


class TestTracking(unittest.TestCase):
    def test_two_objects_keep_their_identity(self):
        _, _, tracks = track(movie({t: (10, 10 + 2 * t) for t in range(6)}, {t: (40, 40) for t in range(6)}))
        self.assertEqual([[s["label_id"] for s in spots] for _, spots, _ in tracks], [[1] * 6, [2] * 6])
        moving, still = (s5.describe(n, spots, links, 10.0) for n, spots, links in tracks)
        self.assertAlmostEqual(moving["TRACK_DISPLACEMENT"], 5 * 2 * 0.2, places=3)
        self.assertAlmostEqual(moving["TRACK_MEAN_SPEED"], 0.04, places=3)
        self.assertEqual((moving["CONFINEMENT_RATIO"], moving["TRACK_DURATION"]), (1.0, 50.0))
        self.assertEqual((still["TRACK_DISPLACEMENT"], still["CONFINEMENT_RATIO"]), (0.0, 0.0))

    def test_places_between_the_voxels(self):
        """S2's labels fit the aligned images only to the nearest voxel. Stage 4 says for each frame how much is missing."""
        labels = movie({0: (10, 10), 1: (10, 11)}, frames=2)
        frames = s5.find_spots(labels, labels, SIZE, [[0, 0, 0.4], [0.5, 0, -0.4]])
        (a,), (b,) = frames
        self.assertAlmostEqual(b["POSITION_X"] - a["POSITION_X"], 0.2 * 0.2)
        self.assertAlmostEqual(b["POSITION_Z"] - a["POSITION_Z"], 0.5)

    def test_a_similar_volume_is_preferred(self):
        labels = np.zeros((2, 3, 80, 80), np.uint16)
        labels[0, 1, 20:26, 20:26] = 1
        labels[1, 1, 20:22, 23:25] = 1          # nearer, but tiny
        labels[1, 1, 24:30, 20:26] = 2          # farther, but the same size
        frames = s5.find_spots(labels, labels, SIZE)
        self.assertEqual([k["SPOT_TARGET_ID"] for k in s5.link_frames(frames)], [2])

    def test_gaps_of_one_and_two_frames_are_closed_but_not_three(self):
        for missing, closed in (((2,), 1), ((2, 3), 1), ((2, 3, 4), 0)):
            _, links, _ = track(movie({t: (10, 10) for t in range(8) if t not in missing}, frames=8))
            self.assertEqual(sum(k["EVENT_TYPE"] == "GAP_CLOSE" for k in links), closed, missing)

    def test_too_far_and_too_short(self):
        self.assertEqual(track(movie({0: (10, 10), 1: (10, 40), 2: (10, 70)}))[1], [])
        self.assertEqual(len(track(movie({t: (10, 10) for t in range(3)}))[2]), 0)

    def test_every_spot_is_in_one_track_at_most(self):
        rng = np.random.default_rng(0)
        labels = np.zeros((10, 3, 80, 80), np.uint16)
        for t in range(10):
            for n in range(1, 25):
                y, x = rng.integers(0, 76, 2)
                labels[t, 1, y:y + 3, x:x + 3] = n
        _, _, tracks = track(labels)
        ids = [s["ID"] for _, spots, _ in tracks for s in spots]
        self.assertEqual(len(ids), len(set(ids)))
        for _, spots, links in tracks:
            self.assertEqual(len(links), len(spots) - 1)
            self.assertTrue(np.all(np.diff([s["FRAME"] for s in spots]) > 0))


class TestFiles(unittest.TestCase):
    def run_stage(self, labels, record={"stage4_segmentation_metrics": {"method": "S0"}}):
        folder = Path(tempfile.mkdtemp())
        write_tiff(folder / "m_mito_labels.tif", labels, SIZE)
        write_tiff(folder / "m_mito_norm.tif", (labels > 0).astype(np.uint16) * 1000, SIZE)
        (folder / "m_provenance.json").write_text(json.dumps({"calibration": SIZE, **record}))
        (folder / "c.yaml").write_text("overrides:\n")
        subprocess.run([sys.executable, SCRIPTS / "stage5a_track.py", "--config", folder / "c.yaml", "--movie-id", "m", "--work-dir", folder], check=True, capture_output=True)
        return folder

    def test_a_record_without_stage_4_is_refused(self):
        """Else the places of S2 would be wrong by up to half a voxel, and nobody would notice."""
        with self.assertRaises(subprocess.CalledProcessError) as stopped:
            self.run_stage(movie(), {})
        self.assertIn(b"Run Stage 4 again", stopped.exception.stderr)

    def test_tables_and_fiji_file(self):
        folder = self.run_stage(movie({t: (10, 10) for t in range(6) if t != 2}, {0: (50, 50)}))
        rows = list(csv.DictReader(open(folder / "m_spots.csv")))
        self.assertEqual([r["FRAME"] for r in rows], ["0", "1", "3", "4", "5"])      # the lone spot is not listed
        self.assertEqual((rows[0]["POSITION_X"], rows[0]["VOLUME"]), ("2.2", "0.36"))
        tracks = list(csv.DictReader(open(folder / "m_tracks.csv")))
        self.assertEqual((tracks[0]["NUMBER_SPOTS"], tracks[0]["NUMBER_GAPS"]), ("5", "1"))
        root = ET.parse(folder / "m_tracks.xml").getroot()
        self.assertEqual((len(root.findall(".//Spot")), len(root.findall(".//Edge"))), (5, 4))
        self.assertEqual(json.loads((folder / "m_provenance.json").read_text())["stage5_tracking_summary"]["total_tracks_filtered"], 1)

    def test_nothing_found_still_gives_all_files(self):
        folder = self.run_stage(movie())
        self.assertEqual(len((folder / "m_spots.csv").read_text().splitlines()), 1)
        ET.parse(folder / "m_tracks.xml")


if __name__ == "__main__":
    unittest.main()
