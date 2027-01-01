"""outline_pictures.py and outline_charts.py: sheets, tables and charts from what compare_outlines.py saves."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

import helpers
import pictures

SHOW = ("halfway 2um", "majority")


def line(scale):
    return {"objects": [3, 3], "volumes": [scale, 2 * scale, 3 * scale], "to_s0": [scale, scale], "rim": [0.1, 0.6, 0.7, 0.8], "change": [0.1, 0.2, 0.3], "again": [0.5, 0.7], "chance": [0.1, 0.1],
            "volume": [scale, scale], "overlap": [0.5, 0.7], "spill": [0.0, 0.1], "right": 6, "real": 10, "false": 1, "all": 4}


class OutlinePicturesTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def run_script(self, name, *args):
        run = subprocess.run([sys.executable, helpers.REPO / "tda" / f"{name}.py", *map(str, args)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        return run.stdout

    def test_one_sheet_for_each_method_and_one_with_all(self):
        cores = np.zeros((5, 130, 140), np.uint16)
        cores[2, 40:43, 40:43], cores[2, 80:83, 80:83] = 1, 2
        removed = np.where(cores == 2, 0, cores)
        large = np.zeros_like(cores)
        large[2, 38:45, 38:45], large[2, 78:85, 78:85] = 1, 2
        np.savez_compressed(self.folder / "no7_calm.npz", raw=100 + 50.0 * (large > 0), t=4, corner=[0, 0, 0], voxel_um=np.array([1.0, 0.2, 0.2]), S0=large, core=cores,
                            **{SHOW[0]: large, SHOW[1]: cores, "majority over 0.2um3": removed})
        self.run_script("outline_pictures", "--saved", self.folder, "--label", "no7", "--show", *SHOW, "majority over 0.2um3", "--out", self.folder / "out")
        sheets = {name: cv2.imread(str(self.folder / "out" / name / "no7.png")) for name in ("halfway_2um", "majority", "majority_over_0.2um3", "all_methods")}
        width = {name: sheet.shape[1] for name, sheet in sheets.items()}
        self.assertEqual((4 * width["all_methods"], width["majority"]), (6 * width["halfway_2um"], width["halfway_2um"]))      # image, S0, S2 today, then one or three
        self.assertTrue((sheets["halfway_2um"] != sheets["majority"]).any())
        # An object that was removed gets a cross in its middle, in the picture of that method only
        column = width["majority"] // 4
        left, right = (sheets["majority_over_0.2um3"][:, part] for part in (slice(0, 3 * column), slice(3 * column, None)))
        white = lambda picture: int((picture[62:62 + 440] == pictures.CROSS_COLOUR).all(-1).sum())
        self.assertGreater(white(right), 20)
        self.assertEqual((white(left), white(sheets["majority"])), (0, 0))

    def test_the_base_line_is_in_every_sheet(self):
        image = np.zeros((5, 130, 140), np.uint16)
        image[2, 40:43, 40:43] = 1
        np.savez_compressed(self.folder / "no7_calm.npz", raw=100 + 50.0 * image, t=4, corner=[0, 0, 0], voxel_um=np.array([1.0, 0.2, 0.2]), S0=image, core=image,
                            **{name: image for name in SHOW})
        self.run_script("outline_pictures", "--saved", self.folder, "--label", "no7", "--beside", "majority", "--show", SHOW[0], "--sheet", "round2", "--out", self.folder / "out")
        width = [cv2.imread(str(self.folder / "out" / name / "no7.png")).shape[1] for name in ("halfway_2um", "round2")]
        self.assertEqual(width[0], width[1])
        self.assertFalse((self.folder / "out/majority").exists())
        self.assertEqual(width[0] % 5, 0)

    def test_the_places_with_most_removed_objects_are_added(self):
        cores = np.zeros((5, 400, 400), np.uint16)
        for n, (y, x) in enumerate([(50, 50), (60, 50), (50, 350), (350, 350), (200, 200)], start=1):
            cores[2, y:y + 3, x:x + 3] = n
        only_one_left = np.where(cores == 5, cores, 0)
        np.savez_compressed(self.folder / "no7_calm.npz", raw=100 + 50.0 * (cores > 0), t=4, corner=[0, 0, 0], voxel_um=np.array([1.0, 0.2, 0.2]), S0=cores, core=cores,
                            **{SHOW[1]: cores, "majority over 0.2um3": only_one_left})
        self.run_script("outline_pictures", "--saved", self.folder, "--label", "no7", "--show", SHOW[1], "majority over 0.2um3", "--out", self.folder / "out")
        usual, cleaned, both = (cv2.imread(str(self.folder / "out" / name / "no7.png")) for name in ("majority", "majority_over_0.2um3", "all_methods"))
        row = pictures.WINDOW_PX * pictures.ZOOM + 28
        self.assertEqual([round((sheet.shape[0] - usual.shape[0]) / row, 2) for sheet in (cleaned, both)], [3, 3])
        column = cleaned.shape[1] // 4
        crosses = [int((cleaned[usual.shape[0] + i * row:][:row, 3 * column:] == pictures.CROSS_COLOUR).all(-1).sum()) for i in range(3)]
        self.assertGreater(crosses[0], 1.5 * crosses[1])                    # two objects in the first place, one in each of the others
        self.assertGreater(min(crosses), 20)

    def test_blinded_sheet(self):
        """Letters instead of names, no counts, and no colours that give S2's methods away; the key says which is which."""
        cores = np.zeros((5, 130, 140), np.uint16)
        cores[2, 40:43, 40:43], cores[2, 80:83, 80:83] = 1, 2
        np.savez_compressed(self.folder / "no7_other.npz", raw=100 + 50.0 * (cores > 0), t=4, corner=[0, 0, 0], voxel_um=np.array([1.0, 0.2, 0.2]), S0=cores, core=cores,
                            **{SHOW[1]: cores})
        self.run_script("outline_pictures", "--saved", self.folder, "--label", "no7", "--frame", "other", "--show", SHOW[1], "--blind", "--out", self.folder / "out")
        self.assertEqual(sorted(file.name for file in (self.folder / "out").iterdir()), ["no7.png", "no7_key.json"])
        key = json.loads((self.folder / "out/no7_key.json").read_text())
        self.assertEqual((sorted(key), sorted(key.values())), (["A", "B", "C"], ["S0", "S2 today", "majority"]))
        sheet = cv2.imread(str(self.folder / "out/no7.png"))
        column = sheet.shape[1] // 4
        colours = [{tuple(c) for c in sheet[62:62 + 440, i * column + 3:(i + 1) * column - 3].reshape(-1, 3).tolist() if max(c) - min(c) > 30} for i in range(1, 4)]
        self.assertEqual([len(c) for c in colours], [2, 2, 2])
        self.assertTrue(colours[0].isdisjoint(colours[1]) and colours[1].isdisjoint(colours[2]))

    def test_tables_and_charts(self):
        for name, scale in (("dim_small_seed1", 1.0), ("dim_varied_seed1", 0.8), ("no7", 0.5), ("no12", 1.5)):
            folder = self.folder / ("real" if name.startswith("no") else "movies")
            folder.mkdir(exist_ok=True)
            values = line(scale) | ({"objects": 6} if folder.name == "movies" else {})
            result = {"label": name, "movie": name, "look": "dim", "s0_objects": 3, "variants": {"core": values, SHOW[0]: values, SHOW[1]: values | ({} if folder.name == "movies" else {"objects": [2, 1]})}}
            (folder / f"{name}.json").write_text(json.dumps(result))
        self.run_script("outline_charts", "--movies", self.folder / "movies", "--recordings", self.folder / "real", "--show", "core", SHOW[0], "--out", self.folder / "out")
        read = lambda name: list(csv.DictReader((self.folder / "out" / name).read_text().splitlines()))
        movies = {(r["shapes"], r["variant"]): r for r in read("movies.csv")}
        self.assertEqual(len(movies), 2 * 3)                                                        # the tables hold all variants, the charts those of --show
        row = movies["varied", SHOW[0]]
        self.assertEqual([float(row[k]) for k in ("volume", "overlap", "spill", "f1", "false")], [0.8, 0.6, 0.05, 0.75, 0.25])
        recordings = {(r["label"], r["variant"]): r for r in read("recordings.csv")}
        row = recordings["no12", SHOW[1]]
        self.assertEqual([float(row[k]) for k in ("objects", "kept", "volume_um3", "to_s0", "rim", "dark", "change", "again", "chance")], [1.5, 0.5, 3.0, 1.5, 0.65, 0.25, 0.2, 0.6, 0.1])
        for name in ("movies.png", "recordings.png"):
            self.assertGreater(cv2.imread(str(self.folder / "out" / name)).std(), 1)


if __name__ == "__main__":
    unittest.main()
