"""classify_construct.py: names to labels, with a small plasmid table."""

import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

import classify_construct as cc

CLI = SCRIPT_DIR / "classify_construct.py"

HEADER = ["s", "sequenced? (date)", "does this plasmid make FP positive cells?", "glycerol stock?",
          "-20 DNA duplicate?", "addgene submission?", "plasmid ID", "name (Prom_GOI_3')",
          "gateway compnent?", "localization sequence?", "GOI? tag?", "Fluorescent Protein 1 (ME)",
          "Fluorescent Protein 2 (3')", "p2a", "uas, MCS, promoter?", "antibiotic",
          "plasmid description/elements", "full map?", "long term use", "Forward Primer",
          "Reverse Primer", "product size "]

# (plasmid ID, name, localization, FP1, FP2) -- made up, in the layout of a real plasmid table.
MINI_ROWS = [
    ("ABC001", "pPROM::mitopaGFP_p2a-tagRFPt", "mito", "paGFP", "tagRFPT"),
    ("def01", "pUAS4_tagRFPt_p2a-mRuby2", "-", "tagRFPt (middle)", "ruby2"),
    ("XYZ009", "pProm_tagRFPt_p2a-tagRFPt", "no", "tagRFPT (middle)", "tagRFPT (3')"),
    ("QR19", "pUAS-mlsEGFP", "mito", "EGFP", ""),
    ("VW002", "pProm_EGFP_p2a-mitoTAGRFPT", "mito", "EGFP", "tagRFPt"),
    ("VW008", "pUAS4_EGFP_p2a-mit0TagRFPT", "mito", "EGFP", "tagRFPt"),
    ("54282", "mEmeraldTOMM20N10", "mito", "mEmerald", ""),
    ("55796", "mitodendra2", "mito", "dendra2", ""),
    ("45161", "pcDNA3_Drp1K38A", "mito", "", ""),
    ("xyz026", "pEntry_drp1k38a", "no", "", ""),
    ("UVW22-3", "pEntry_tagBFP2-Farn_(stop)_p2a", "mem", "tagBFP2", ""),
    ("UVW22-4", "pProm_tagBFP2-farn-p2a_polyA", "mem", "tagBFP2", ""),
    ("UVW23-3.2", "pProm_geneA_p2a-eGFP", "", "EGFP", ""),
    ("p900", "pProm_nlsturboRFP (good one is \"4\")", "nuc", "turboRFP", ""),
    ("p900", "prom_gal4uas_nlsturboRFP", "nuc", "turboRFP", ""),
    ("55295", "mTagBFP2-Farnesyl-5", "mem", "mTagBFP2\n                        \n   ", ""),
    ("250205", "test row: 6-digit numeric ID that hides inside the date 20250205", "mito", "EGFP", ""),
    ("t9k233", "pEntry_nlsmCherry", "nucleus", "mCherry", ""),
]


def write_mini_csv(path: Path, bom: bool = False) -> Path:
    """Write the mini table with the full 22-column header (optionally with a BOM)."""
    with open(path, "w", encoding="utf-8-sig" if bom else "utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        for i, (pid, name, loc, fp1, fp2) in enumerate(MINI_ROWS):
            row = [""] * len(HEADER)
            row[0], row[6], row[7], row[9], row[11], row[12] = str(i), pid, name, loc, fp1, fp2
            row[16] = "multi-line\ndescription cell"
            w.writerow(row)
    return path


def run_cli(*args: str) -> subprocess.CompletedProcess:
    """Run the classifier CLI in a subprocess with the current interpreter."""
    env = dict(os.environ)
    env.pop("MITO_PLASMID_CSV", None)
    return subprocess.run([sys.executable, str(CLI), *args], capture_output=True, text=True, env=env)


def read_csv(path: Path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


class MiniTableTests(unittest.TestCase):
    """Behaviour on the inline mini table."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls.tmp.name)
        cls.csv_path = write_mini_csv(cls.tmp_path / "mini.csv")
        cls.lex = cc.load_lexicon()
        cls.table = cc.load_construct_table(cls.csv_path, cls.lex)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def classify(self, name, overrides=None, extra=()):
        return cc.classify_name(name, self.table, self.lex, overrides, extra)

    # --- names as people write them -------------------------------------------
    def test_abc01_photoactivatable(self):
        c = self.classify("07mar2024abc01def01-B.sld")
        self.assertEqual(c.label, "MITO_PHOTOACTIVATABLE")
        self.assertEqual((c.mito_fp, c.fp_class, c.mito_color), ("paGFP", "photoactivatable", "green"))
        self.assertIn("plasmid:ABC001(mito,paGFP)", c.evidence)
        self.assertIn("plasmid:def01(-)", c.evidence)

    def test_xyz09_qr19_mito_egfp(self):
        c = self.classify("max_d311nov23xyz09qr19t1L_0-49.tif")
        self.assertEqual(c.label, "MITO")
        self.assertEqual((c.mito_fp, c.mito_color), ("EGFP", "green"))
        self.assertIn("plasmid:QR19(mito,EGFP)", c.evidence)
        self.assertIn("plasmid:XYZ009(no)", c.evidence)
        self.assertIn("QR19=pUAS-mlsEGFP", c.matched_ids)

    def test_mls_tag(self):
        c = self.classify("MAXmlsEGFP_T3RMar07_20TL_16bit.tif")
        self.assertEqual(c.label, "MITO")
        self.assertEqual(c.mito_fp, "EGFP")
        self.assertIn("mls_tag", c.evidence)

    def test_red_mito_vw002(self):
        for name in ("cell_vw02_x.sld", "VW002.tif", "vw0002 2025.tif"):
            c = self.classify(name)
            self.assertEqual(c.label, "MITO", name)
            self.assertEqual((c.mito_fp, c.mito_color), ("tagRFPT", "red"), name)
            self.assertTrue(c.red_mito_flag, name)

    def test_misspelled_mit0(self):
        c = self.classify("vw8_run.sld")
        self.assertEqual((c.label, c.mito_fp), ("MITO", "tagRFPT"))

    def test_fp_before_marker(self):
        c = self.classify("54282_cell.sld")
        self.assertEqual((c.label, c.mito_fp), ("MITO", "mEmerald"))

    def test_xyz09_only_not_mito(self):
        self.assertEqual(self.classify("xyz09.sld").label, "NOT_MITO")

    def test_nothing_review_normal(self):
        c = self.classify("random_cells_2024.sld")
        self.assertEqual((c.label, c.review_priority), ("REVIEW", "normal"))

    def test_common_marker_review_high(self):
        c = self.classify("cell3_TMRM_2024.sld")
        self.assertEqual((c.label, c.review_priority), ("REVIEW", "high"))
        self.assertIn("common_marker:tmrm", c.evidence)

    def test_drp1_never_mito(self):
        c = self.classify("drp1k38a_only.sld")
        self.assertEqual((c.label, c.review_priority), ("REVIEW", "high"))
        # Explained by a recognized non-mito Drp1 plasmid -> NOT_MITO.
        c2 = self.classify("xyz26_drp1k38a.sld")
        self.assertEqual(c2.label, "NOT_MITO")
        # Mito-localized row with no FP (45161 Drp1K38A) is not fluorescence evidence.
        c3 = self.classify("45161_fish.sld")
        self.assertEqual((c3.label, c3.review_priority), ("REVIEW", "high"))

    def test_photoconvertible(self):
        c = self.classify("55796_conv.tif")
        self.assertEqual((c.label, c.fp_class), ("MITO_PHOTOACTIVATABLE", "photoconvertible"))
        self.assertIn("red after", c.reasons)

    def test_constitutive_beats_photo(self):
        c = self.classify("abc01_qr19.sld")
        self.assertEqual(c.label, "MITO")
        self.assertIn("constitutive evidence wins", c.reasons)

    def test_mito_keyword_photo_fp(self):
        self.assertEqual(self.classify("mito-paGFP_act.sld").label, "MITO_PHOTOACTIVATABLE")
        self.assertEqual(self.classify("mito_only.sld").label, "MITO")

    def test_reporter_with_mito_word_goes_to_review(self):
        for name in ("mitotracker_red.sld", "mito-GCaMP6.tif", "cell_mitoTimer.tif"):
            c = self.classify(name)
            self.assertEqual((c.label, c.review_priority), ("REVIEW", "high"), name)

    def test_conflict_keyword_vs_nonmito_plasmid(self):
        c = self.classify("mito_xyz09.sld")
        self.assertEqual(c.label, "REVIEW")
        self.assertIn("Conflict", c.reasons)

    def test_override_beats_heuristics(self):
        ov_path = self.tmp_path / "ov.csv"
        ov_path.write_text("pattern,label,note\n# comment line\n*XYZ09*,MITO,lab says mito dye\n"
                           "*.tif,NOT_MITO,catch-all\n", encoding="utf-8")
        ovs = cc.load_overrides(ov_path)
        c = self.classify("sub/dir/xyz09.sld", ovs)
        self.assertEqual(c.label, "MITO")
        self.assertTrue(c.evidence.startswith("override:*XYZ09*"))
        self.assertEqual(self.classify("MAXmlsEGFP.tif", ovs).label, "NOT_MITO")
        # Matches the relative path too.
        ovs2 = [{"pattern": "exp1/*", "label": "REVIEW", "note": ""}]
        self.assertEqual(self.classify("exp1/mlsEGFP.sld", ovs2).label, "REVIEW")

    def test_override_bad_label(self):
        bad = self.tmp_path / "bad.csv"
        bad.write_text("pattern,label,note\n*x*,MAYBE,\n", encoding="utf-8")
        with self.assertRaises(cc.InputError):
            cc.load_overrides(bad)

    # --- ID normalisation ------------------------------------------------------
    def test_normalize_id_padding(self):
        self.assertEqual(cc.normalize_id("abc01"), cc.normalize_id("ABC001"))
        self.assertEqual(cc.normalize_id("abc0001"), cc.normalize_id("ABC001"))
        self.assertEqual(cc.normalize_id("p800?"), ("p", 800, ""))
        self.assertEqual(cc.normalize_id("UVW23-3.2"), ("uvw", 23, "3.2"))
        self.assertEqual(cc.normalize_id("UVW23_6.3"), ("uvw", 23, "6.3"))
        self.assertEqual(cc.normalize_id("t9k218"), ("t9k", 218, ""))
        self.assertEqual(cc.normalize_id("23348"), ("", 23348, ""))
        for name in ("x_abc01_y.sld", "x_ABC001_y.sld", "x_abc0001_y.sld"):
            hits, _ = cc.find_ids_in_name(name, self.table, self.lex)
            self.assertEqual(hits, [("abc", 1, "")], name)

    def test_dates_never_ids(self):
        for name in ("feb2025.sld", "dec21.sld", "mar2025.sld", "07mar2024_dec21_mar2025.sld"):
            hits, unknown = cc.find_ids_in_name(name, self.table, self.lex)
            self.assertEqual((hits, unknown), ([], []), name)

    def test_eight_digit_date_not_addgene(self):
        hits, _ = cc.find_ids_in_name("20250205_cell.sld", self.table, self.lex)
        self.assertEqual(hits, [])
        hits, _ = cc.find_ids_in_name("x250205_cell.sld", self.table, self.lex)
        self.assertEqual(hits, [("", 250205, "")])

    def test_suffixed_ids(self):
        self.assertIn("plasmid:UVW22-3(mem)", self.classify("uvw22-3_a.sld").evidence)
        self.assertIn("UVW23-3.2", self.classify("UVW23-3.2.tif").evidence)
        c = self.classify("uvw22.sld")  # base absent, several suffix variants
        self.assertEqual(c.label, "REVIEW")
        self.assertIn("unknown_id:uvw22", c.evidence)

    def test_unknown_id(self):
        c = self.classify("xyz99_cell.sld")
        self.assertEqual((c.label, c.review_priority), ("REVIEW", "normal"))
        self.assertIn("unknown_id:xyz99", c.evidence)

    def test_decoys(self):
        for name in ("acta2_cell.sld", "smtx.sld", "walls.sld", "small.sld", "mtsat.sld",
                     "p2a_construct.sld"):
            c = self.classify(name)
            self.assertEqual(c.evidence, "", name)
            self.assertEqual(c.label, "REVIEW", name)

    def test_letter_boundary_short_markers(self):
        self.assertIn("common_marker:mt", self.classify("mt-x_2025.sld").evidence)
        self.assertIn("common_marker:mcu", self.classify("5mcu3.sld").evidence)
        self.assertNotIn("mcu", self.classify("smcurve.sld").evidence)

    def test_extra_names(self):
        c = self.classify("Series_20.sld", extra=["mlsEGFP photactivate"])
        self.assertEqual(c.label, "MITO")

    # --- table loading -------------------------------------------------------
    def test_duplicate_ids_merged(self):
        rec = self.table.plasmids[("p", 900, "")]
        self.assertEqual(len(rec.ids), 2)
        self.assertTrue(any("twice" in q for q in self.table.notes))

    def test_multiline_cell_and_bom(self):
        bom_csv = write_mini_csv(self.tmp_path / "mini_bom.csv", bom=True)
        t = cc.load_construct_table(bom_csv, self.lex)
        self.assertEqual(len(t.plasmids), len(self.table.plasmids))
        self.assertEqual(t.plasmids[("", 55295, "")].proteins[0].name, "BFP")

    def test_missing_column_error(self):
        bad = self.tmp_path / "bad_header.csv"
        bad.write_text("a,b\n1,2\n", encoding="utf-8")
        with self.assertRaises(cc.InputError):
            cc.load_construct_table(bad, self.lex)

    # --- scanning, reports and CLI ---------------------------------------------
    def test_scan_directory_skips_junk(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "a").mkdir()
            for n in ("a/mls1.sld", "a/x.TIF", "~$lock.sld", ".hid.tif", "notes.txt", "b.ome.tif"):
                (root / n).write_bytes(b"")
            (root / "movie.sldy").mkdir()
            (root / "movie.sldy" / "inner.tif").write_bytes(b"")
            got = sorted(cc.scan_directory(root, self.lex))
            self.assertEqual(got, ["a/mls1.sld", "a/x.TIF", "b.ome.tif", "movie.sldy"])

    def test_names_file_cli_and_columns(self):
        with tempfile.TemporaryDirectory() as d:
            names = Path(d) / "names.txt"
            names.write_text("07mar2024abc01def01-B.sld\n# comment\n\ncell3_TMRM_2024.sld\n"
                             "random_cells_2024.sld\nxyz09.sld\n", encoding="utf-8")
            out = Path(d) / "out"
            r = run_cli("--plasmid-csv", str(self.csv_path), "--names-file", str(names), "--out", str(out))
            self.assertEqual(r.returncode, 0, r.stderr)
            rows = read_csv(out / "mito_classification.csv")
            self.assertEqual(list(rows[0].keys()), cc.COLUMNS)
            self.assertEqual([x["label"] for x in rows],
                             ["MITO_PHOTOACTIVATABLE", "REVIEW", "REVIEW", "NOT_MITO"])
            review = read_csv(out / "mito_review.csv")
            self.assertEqual(list(review[0].keys()), cc.COLUMNS)
            self.assertEqual([x["review_priority"] for x in review], ["high", "normal"])

    def test_missing_table_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_cli("--plasmid-csv", str(Path(d) / "missing.csv"), "--names-file", str(Path(d) / "n.txt"), "--out", d)
            self.assertEqual(r.returncode, 2)
            self.assertIn("missing.csv", r.stderr)


if __name__ == "__main__":
    unittest.main()
