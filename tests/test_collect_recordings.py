"""collect_recordings.py, slidebook.py and merge_shards.py, with small stand-ins for the Bio-Formats programs."""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from helpers import SCRIPTS

import collect_recordings
import slidebook

PIXELS = ('<Image Name="{name}"><Pixels SizeX="64" SizeY="48" SizeZ="{z}" SizeC="2" SizeT="{t}" Type="uint16" PhysicalSizeX="160" '
          'PhysicalSizeXUnit="nm" PhysicalSizeY="0.16" PhysicalSizeZ="1.0" {step}><Channel Name="488"/><Channel Name="561"/></Pixels></Image>')
FILE = ('<OME xmlns="x" xmlns:xsi="y" xsi:schemaLocation="z">' + PIXELS.format(name="cell / t1", z=20, t=12, step='TimeIncrement="11.7"')
        + PIXELS.format(name="MAX", z=1, t=1, step="") + "</OME>")
SHOWINF = '''#!/bin/sh
case "$*" in *-version*) echo "Version: 8.5.0"; exit 0;; esac
for file; do :; done
echo "$file" >> {log}
case "$file" in *broken*) echo "The file is not a valid SlideBook document" >&2; exit 1;; *odd*) echo "reader failure" >&2; exit 1;; esac
cat {xml}
'''
BFCONVERT = '''#!/bin/sh
for target; do :; done
printf "image" > "$target"
case "$*" in *stopped*) echo "out of memory" >&2; exit 1;; esac
'''
TABLE = "plasmid ID,name (Prom_GOI_3'),localization sequence?,Fluorescent Protein 1 (ME),Fluorescent Protein 2 (3')\nQR19,pUAS-mlsEGFP,mito,EGFP,\nXYZ009,pProm_tagRFPt,no,tagRFPT,\n"


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@unittest.skipIf(sys.platform.startswith("win"), "the stand-ins are shell scripts")
class CollectTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.source, self.log, xml, tools = (self.folder / n for n in ("source", "opened.txt", "file.xml", "tools"))
        xml.write_text(FILE)
        tools.mkdir()
        for name, text in (("showinf", SHOWINF.format(log=self.log, xml=xml)), ("bfconvert", BFCONVERT)):
            (tools / name).write_text(text)
            (tools / name).chmod(0o755)
        self.env = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "BF_CP": "SlideBook6Reader.jar"}

    def add(self, *names, size=70_000, content=b"\x01"):
        for name in names:
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content * size)

    def run_script(self, script, *args, expect=0):
        done = subprocess.run([sys.executable, str(SCRIPTS / script), *(str(a) for a in args)], env=self.env, capture_output=True, text=True)
        self.assertEqual(done.returncode, expect, done.stdout + done.stderr)
        return done.stdout + done.stderr

    def collect(self, out, *args, expect=0):
        self.run_script("collect_recordings.py", self.source, self.folder / out, *args, expect=expect)
        return self.folder / out

    def test_scan_lists_recordings_and_marks_the_time_lapses(self):
        self.add("2024/a.sld", "b.sldy")
        out = self.collect("out", "--raw-root", "/raw/")
        inventory = rows(out / "sld_4d_inventory.csv")
        self.assertEqual([(r["sld_filename"], r["series_index"], r["is_4d_timelapse"]) for r in inventory],
                         [("a.sld", "0", "True"), ("a.sld", "1", "False"), ("b.sldy", "0", "True"), ("b.sldy", "1", "False")])
        first = inventory[0]
        self.assertEqual((first["phys_size_x_um"], first["time_interval_s"], first["analysis_tier"], first["cohort_year"]), ("0.16", "11.7", "full", "2024"))
        self.assertEqual((first["channel_names"], first["channel_colors"], first["channel_roles_guess"]), ("488|561", "green|red", "mito=1;cell=2"))
        self.assertEqual((out / "movie_list.txt").read_text().splitlines(),
                         ["/raw/2024/a__S00_cell_t1.ome.tif", "/raw/unclassified/b__S00_cell_t1.ome.tif"])
        self.assertFalse(list(out.rglob("*.tif")))
        self.assertEqual(json.loads((out / "extraction_provenance.json").read_text())["settings"]["collect_recordings"]["MIN_SLICES"], 15)

    def test_every_file_gets_a_line_that_says_what_is_wrong(self):
        self.add("stub.sld", size=100)
        self.add("~lock.sld")
        self.add("zeros.sld", content=b"\0")
        self.add("broken.sld", "odd_small.sld")
        self.add("odd_large.sld", size=1_200_000)
        (self.folder / "list.txt").write_text("# comment\n" + "\n".join(p.name for p in self.source.iterdir()) + "\ngone.sld\n")
        out = self.collect("out", "--file-list", self.folder / "list.txt")
        self.assertEqual({r["sld_filename"]: r["status"] for r in rows(out / "sld_health_audit.csv")}, {
            "stub.sld": "SKIPPED_STUB", "~lock.sld": "SKIPPED_TEMP_OR_LOCK", "zeros.sld": "EMPTY_OR_NULL_FILE", "broken.sld": "SLIDEBOOK_IMAGE_RECORDS_ERR",
            "odd_small.sld": "EMPTY_SLIDE_HEADER_ONLY", "odd_large.sld": "OTHER_ERR", "gone.sld": "UNREADABLE_FILE"})
        self.assertNotIn("~lock", self.log.read_text())

    def test_extraction_writes_image_channels_and_checksum_once(self):
        self.add("2024/a.sld")
        out = self.collect("out", "--extract")
        image = out / "2024/a__S00_cell_t1.ome.tif"
        self.assertEqual(image.read_text(), "image")
        channels = json.loads((out / "2024/a__S00_cell_t1.channels.json").read_text())
        self.assertEqual((channels["channel_mito"], channels["channel_cell"], channels["confidence"]), (1, 2, "assumed_green"))
        self.assertEqual((out / "extracted_checksums.sha256").read_text(), f"{slidebook.sha256(image)}  2024/{image.name}\n")
        self.assertEqual(sorted(p.name for p in image.parent.iterdir()), ["a__S00_cell_t1.channels.json", image.name])
        image.write_text("extracted before")
        self.collect("out", "--extract")
        self.assertEqual(image.read_text(), "extracted before")

    def test_a_stopped_extraction_leaves_no_image_under_the_final_name(self):
        self.add("2024/stopped.sld", "2024/fine.sld")
        out = self.collect("out", "--extract", expect=1)
        self.assertEqual([p.name for p in out.glob("2024/*.ome.tif")], ["fine__S00_cell_t1.ome.tif"])

    def test_two_jobs_do_not_share_an_unfinished_image(self):
        folder, seen = self.folder / "two", []
        folder.mkdir()
        program = slidebook.BioFormats.__new__(slidebook.BioFormats)
        program.bfconvert = "bfconvert"

        def run(*words):
            seen.append(Path(words[-1]))
            seen[-1].write_text("image")
            if len(seen) == 1:
                self.assertEqual(program.extract("a.sld", 0, folder / "a.ome.tif"), "")      # the second job, while the first still writes
            return 0, "", ""

        program.run = run
        self.assertEqual(program.extract("a.sld", 0, folder / "a.ome.tif"), "")
        self.assertNotEqual(*seen)
        self.assertEqual([p.name for p in folder.iterdir()], ["a.ome.tif"])

    def test_names_decide_which_files_are_opened(self):
        self.add("qr19_cell.sld", "xyz09.sld", "cells.sld")
        (self.folder / "table.csv").write_text(TABLE)
        for only_mito, opened in (((), 3), (("--only-mito",), 1)):
            self.log.write_text("")
            out = self.collect(f"out{opened}", "--plasmid-csv", self.folder / "table.csv", *only_mito)
            self.assertEqual(len(self.log.read_text().splitlines()), opened)
            self.assertEqual({r["rel_path"]: r["label"] for r in rows(out / "mito_classification.csv")},
                             {"qr19_cell.sld": "MITO", "xyz09.sld": "NOT_MITO", "cells.sld": "REVIEW"})
        first = rows(out / "sld_4d_inventory.csv")[0]
        self.assertEqual((first["mito_label"], first["mito_fp"], first["channel_assignment_confidence"]), ("MITO", "EGFP", "agree"))

    def test_limits_can_be_changed_in_the_config(self):
        self.add("a.sld")
        config = self.folder / "config.yaml"
        config.write_text("overrides:\n  collect_recordings:\n    MIN_FRAMES: 20\n    MIN_FRAMES_SHORT: 13\n")
        self.assertEqual((self.collect("out", "--config", config) / "movie_list.txt").read_text(), "")

    def test_nothing_is_written_into_the_source(self):
        self.add("a.sld")
        self.run_script("collect_recordings.py", self.source, self.source, expect=1)

    def test_parts_put_together_equal_one_run(self):
        self.add("2024/a.sld", "2024/qr19.sld", "2024/sub dir/c.sld", "2025/d.sld", "2025/broken.sld", "2025/~lock.sld")
        (self.folder / "table.csv").write_text(TABLE)
        options = ("--extract", "--raw-root", "/raw", "--plasmid-csv", self.folder / "table.csv")
        whole, parts, merged = self.collect("whole", *options), self.folder / "parts", self.folder / "merged"
        for k in (1, 2, 4):
            self.collect("images", *options, "--shard", f"{k}/4", "--report-dir", parts)
        merge = lambda **kw: self.run_script("merge_shards.py", parts, merged, "--expected-shards", 4, "--raw-root", "/raw", **kw)
        self.assertIn("missing parts: [3]", merge(expect=3))
        self.collect("images", *options, "--shard", "3/4", "--report-dir", parts)
        merge()
        for name in ("sld_4d_inventory.csv", "sld_health_audit.csv", "movie_list.txt", "mito_classification.csv", "mito_review.csv", "extracted_checksums.sha256"):
            self.assertEqual((merged / name).read_bytes(), (whole / name).read_bytes(), name)
        (parts / "sld_4d_inventory_shard5.csv").write_bytes((parts / "sld_4d_inventory_shard1.csv").read_bytes())
        self.assertIn("in more than one part", merge(expect=2))


class ReadingTest(unittest.TestCase):
    def test_time_step_from_the_slices(self):
        planes = "".join(f'<Plane TheT="{t}" DeltaT="{11700 * t}" DeltaTUnit="ms"/>' for t in range(3))
        xml = f'<OME><Image><Pixels SizeT="3" PhysicalSizeX="2" PhysicalSizeXUnit="parsec">{planes}</Pixels></Image></OME>'
        recording = slidebook.read_ome_xml(xml)[0]
        self.assertEqual((recording["time_interval_s"], recording["phys_size_x_um"], recording["calibration_complete"]), (11.7, None, False))

    def test_colors(self):
        for channel, color in ((("640 nm",), "far_red"), (("mCherry",), "red"), (("Open",), "unknown"), (("x", 610.0), "red"), (("x", None, 488.0), "green"),
                               (("ch", None, None, "Alexa647"), "far_red")):
            self.assertEqual(slidebook.channel_color(*channel), color, channel)

    def test_channels_are_only_guessed_when_clear(self):
        for colors, mito, answer in ((["green", "red"], "red", ("mito=2;cell=1", "agree")), (["red", "green"], "", ("mito=2;cell=1", "assumed_green")),
                                     (["green", "green"], "green", ("", "conflict")), (["green", "unknown"], "green", ("", "conflict")),
                                     (["unknown", "unknown"], "red", ("", "unknown")), (["green"], "green", ("", "single_channel"))):
            self.assertEqual(slidebook.guess_channels(colors, mito), answer)

    def test_year(self):
        for path, year in (("x/AB_2019_Fall/cell.sld", "2019"), ("2021Summer/x/abc.sld", "2021"), ("run_20190/abc.sld", "unclassified"), ("x/20240514.sld", "2024")):
            self.assertEqual(collect_recordings.cohort_year(Path(path)), year)

    def test_parts_cover_every_file_once(self):
        files = list(range(23))
        for n in (1, 5, 23, 30):
            taken = []
            for k in range(1, n + 1):
                part, parts = collect_recordings.read_shard(f"{k}/{n}")
                taken += files[part - 1::parts]
            self.assertEqual(sorted(taken), files)
        for wrong in ("0/5", "6/5", "a/b", "3"):
            with self.assertRaises(SystemExit):
                collect_recordings.read_shard(wrong)


if __name__ == "__main__":
    unittest.main()
