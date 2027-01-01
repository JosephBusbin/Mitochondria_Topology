"""Images must come back unchanged, with the right pixel sizes, from every format we meet."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import helpers  # noqa: F401
import tiff_io
from tiff_io import read_tiff, reorder_axes, write_tiff

SIZE = {"dx_um": 0.16, "dy_um": 0.17, "dz_um": 1.5, "dt_s": 11.7}
SAME = {"PhysicalSizeX": 0.16, "PhysicalSizeY": 0.17, "PhysicalSizeZ": 1.5, "TimeIncrement": 11.7}

# As written by bfconvert: a schema location, mixed units, and times only per plane
OME = ('<?xml version="1.0"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" '
       'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://a http://b.xsd"><Image><Pixels '
       'PhysicalSizeX="160" PhysicalSizeXUnit="nm" PhysicalSizeY="0.16" PhysicalSizeYUnit="µm" PhysicalSizeZ="1.0" {extra}>'
       '<Plane TheT="0" DeltaT="0" DeltaTUnit="ms"/><Plane TheT="1" DeltaT="11700" DeltaTUnit="ms"/>'
       '<Plane TheT="2" DeltaT="23400" DeltaTUnit="ms"/></Pixels></Image></OME>')


class TestFiles(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def test_every_format_keeps_image_and_sizes(self):
        rng = np.random.default_rng(0)
        for name in ("a.ome.tif", "a.tif"):
            for kind in ("uint8", "uint16", "float32", "int32"):
                for axes, shape in (("TCZYX", (2, 3, 4, 8, 9)), ("TZYX", (3, 4, 8, 9)), ("ZYX", (3, 8, 9)), ("YX", (8, 9))):
                    image = rng.integers(0, 200, shape).astype(kind)
                    write_tiff(self.folder / name, image, SIZE, axes=axes, compression="zlib")
                    back, info = read_tiff(self.folder / name, axes=axes)
                    self.assertEqual(back.dtype, image.dtype)
                    np.testing.assert_array_equal(back, image)
                    for key in ("PhysicalSizeX", "PhysicalSizeY"):
                        self.assertAlmostEqual(info[key], SAME[key], places=4, msg=(name, kind, axes))

    def test_all_sizes_come_back(self):
        for name in ("a.ome.tif", "a.tif"):
            write_tiff(self.folder / name, np.zeros((3, 4, 8, 9), np.uint16), SIZE)
            info = read_tiff(self.folder / name)[1]
            self.assertNotIn("_warnings", info)
            for key, value in SAME.items():
                self.assertAlmostEqual(info[key], value, places=4)

    def test_missing_sizes_are_reported(self):
        write_tiff(self.folder / "a.tif", np.zeros((3, 4, 8, 9), np.uint16))
        info = read_tiff(self.folder / "a.tif")[1]
        self.assertEqual(len(info["_warnings"]), 4)
        self.assertNotIn("PhysicalSizeX", info)

    def test_missing_axes_are_added(self):
        write_tiff(self.folder / "a.tif", np.zeros((3, 4, 8, 9), np.uint16), axes="TZYX")
        self.assertEqual(read_tiff(self.folder / "a.tif", axes="TCZYX")[0].shape, (3, 1, 4, 8, 9))

    def test_a_failed_write_leaves_the_old_file_and_no_rest(self):
        path = self.folder / "a.tif"
        write_tiff(path, np.ones((4, 4), np.uint8))
        with self.assertRaises(Exception):
            write_tiff(path, np.zeros((4, 4), np.uint8), compression="nonsense")
        self.assertEqual(read_tiff(path)[0].max(), 1)
        self.assertEqual([p.name for p in self.folder.iterdir()], ["a.tif"])


class TestAxes(unittest.TestCase):
    def test_reorder(self):
        image = np.arange(2 * 3 * 4 * 5 * 6).reshape(2, 3, 4, 5, 6)
        back = reorder_axes(reorder_axes(image, "TCZYX", "TZCYX"), "TZCYX", "TCZYX")
        np.testing.assert_array_equal(back, image)

    def test_a_real_axis_is_never_dropped(self):
        with self.assertRaises(ValueError):
            reorder_axes(np.zeros((5, 4, 8, 8)), "CZYX", "ZYX")


class TestOmeHeader(unittest.TestCase):
    def test_units_and_times_per_plane(self):
        info, problems = tiff_io.parse_ome(OME.format(extra=""))
        self.assertEqual((info, problems), ({"PhysicalSizeX": 0.16, "PhysicalSizeY": 0.16, "PhysicalSizeZ": 1.0, "TimeIncrement": 11.7}, []))

    def test_time_on_the_image_wins(self):
        self.assertEqual(tiff_io.parse_ome(OME.format(extra='TimeIncrement="0.5" TimeIncrementUnit="min"'))[0]["TimeIncrement"], 30)

    def test_unknown_unit_and_broken_header_are_reported(self):
        info, problems = tiff_io.parse_ome(OME.replace('"nm"', '"parsec"').format(extra=""))
        self.assertNotIn("PhysicalSizeX", info)
        self.assertEqual(len(problems), 1)
        self.assertEqual(len(tiff_io.parse_ome("<OME><Image>")[1]), 1)


if __name__ == "__main__":
    unittest.main()
