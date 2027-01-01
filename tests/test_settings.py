"""Paths, overrides and the check whether a finished recording is up to date."""
import importlib
import json
import os
import re
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from helpers import REPO, SCRIPTS
import fingerprints
import settings


class TestConfig(unittest.TestCase):
    def write(self, text):
        folder = Path(tempfile.mkdtemp())
        (folder / "c.yaml").write_text(text)
        return folder / "c.yaml"

    def test_the_shipped_config_has_no_open_paths(self):
        self.assertNotIn("$", str(settings.load_config(REPO / "pipeline_config.yaml")["paths"]))

    def test_paths_come_from_the_environment_first(self):
        with mock.patch.dict(os.environ, {"MITO_DATA_ROOT": "/lab"}, clear=False):
            for name in settings.STORAGE:
                if name != "MITO_DATA_ROOT":
                    os.environ.pop(name, None)
            self.assertEqual(settings.load_config(self.write("a: ${MITO_MODELS_DIR}/x"))["a"], "/lab/models/x")

    def test_unknown_path_is_refused_but_not_in_comments(self):
        with self.assertRaisesRegex(ValueError, "MITO_NOPE"):
            settings.load_config(self.write("a: ${MITO_NOPE}"))
        self.assertEqual(settings.load_config(self.write("a: 1  # ${MITO_NOPE}")), {"a": 1})

    def test_old_config_is_refused(self):
        with self.assertRaisesRegex(ValueError, "old section"):
            settings.load_config(self.write("stage4_hybrid_segmentation:\n  x: 1"))

    def test_override_for_a_script_that_does_not_exist_is_refused(self):
        with self.assertRaisesRegex(ValueError, "stage9"):
            settings.load_config(self.write("overrides:\n  stage9:\n    X: 1"))

    def test_the_modules_of_s2_can_be_overridden_too(self):
        self.assertEqual(settings.load_config(self.write("overrides:\n  outlines:\n    SMALL_UM3: 0"))["overrides"], {"outlines": {"SMALL_UM3": 0}})

    def test_same_paths_as_the_shell_file(self):
        shell = dict(re.findall(r'export (MITO_\w+)="\$\{\1:-(.*)\}"', (SCRIPTS / "mito_env.bash").read_text()))
        python = {k: re.sub(r"\{(\w+)\}", r"${\1}", v).replace("${USER}", "${_MITO_USER}") for k, v in settings.STORAGE.items()}
        self.assertEqual(shell, python)


class TestOverrides(unittest.TestCase):
    def script(self):
        m = types.ModuleType("demo")
        m.__file__, m.LEVEL, m.SIZES, m.helper = "/x/demo.py", 0.5, (1, 2), len
        return m

    def test_value_is_replaced_and_everything_reported(self):
        m = self.script()
        self.assertEqual(settings.use_settings({"overrides": {"demo": {"LEVEL": 0.7}}}, m), {"demo": {"LEVEL": 0.7, "SIZES": (1, 2)}})
        self.assertEqual(m.LEVEL, 0.7)

    def test_misspelled_setting_stops_the_run(self):
        with self.assertRaisesRegex(ValueError, "LEVLE"):
            settings.use_settings({"overrides": {"demo": {"LEVLE": 0.7}}}, self.script())

    def test_scripts_that_take_no_overrides_refuse_them(self):
        config = Path(tempfile.mkdtemp()) / "c.yaml"
        config.write_text("overrides:\n  aggregate:\n    NEAR_EDGE_UM: 3\n")
        with self.assertRaisesRegex(ValueError, "aggregate"):
            settings.load_config(config)

    def test_no_overrides(self):
        self.assertEqual(settings.use_settings({"overrides": None}, self.script())["demo"]["LEVEL"], 0.5)


class TestDefaults(unittest.TestCase):
    def test_they_are_those_of_the_results(self):
        """RESULTS.md was made with these values. If one is changed on purpose, change it in the list too."""
        stored = json.loads((REPO / "tests/settings_of_the_results.json").read_text())
        now = settings.use_settings({}, *(importlib.import_module(name) for name in stored))
        self.assertEqual(json.loads(json.dumps(now)), stored)

    def test_every_script_with_settings_is_known(self):
        self.assertEqual(set(settings.TAKE_OVERRIDES), set(json.loads((REPO / "tests/settings_of_the_results.json").read_text())) | {"collect_recordings", "slidebook"})


class TestYaml(unittest.TestCase):
    def test_the_same_as_pyyaml_on_our_config(self):
        import yaml
        text = (REPO / "pipeline_config.yaml").read_text()
        ours = settings.parse_yaml([settings.without_comment(line) for line in text.splitlines()])
        theirs = yaml.safe_load(text)
        theirs["overrides"] = theirs["overrides"] or {}
        self.assertEqual(ours, theirs)

    def test_values(self):
        lines = ['a: "x # y"  # note', "b: [1, 2.5, k]", "c:", "  d: true", "  e:", "    f: -3", "g: ''"]
        self.assertEqual(settings.parse_yaml([settings.without_comment(line) for line in lines]),
                         {"a": "x # y", "b": [1, 2.5, "k"], "c": {"d": True, "e": {"f": -3}}, "g": ""})

    def test_what_it_cannot_read_is_refused(self):
        with self.assertRaisesRegex(ValueError, "line 2"):
            settings.parse_yaml(["a:", "  - 1"])


class TestUpToDate(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.scripts = self.folder / "scripts"
        shutil.copytree(SCRIPTS, self.scripts, ignore=shutil.ignore_patterns("__pycache__"))
        self.movie = self.folder / "m.ome.tif"
        self.movie.write_bytes(b"x")
        (self.folder / "models").mkdir()
        self.classifier = self.folder / "models/bestman_mito_2d_v4.ilp"
        self.classifier.write_bytes(b"\x89HDF\r\n\x1a\n1")
        self.config = {**settings.load_config(REPO / "pipeline_config.yaml"), "paths": {"models_dir": str(self.folder / "models")}}
        self.before = self.prints()

    def prints(self):
        return fingerprints.stage_fingerprints(self.config, self.movie, self.scripts)

    def changed(self):
        now = self.prints()
        return [stage for stage in (3, 4, 5) if now[stage] != self.before[stage]]

    def test_imported_scripts_count(self):
        self.assertLessEqual({"settings.py", "split_touching.py", "stage4_segment.py", "tiff_io.py"}, set(fingerprints.files_of_stage(4)))
        self.assertEqual(fingerprints.files_of_stage(3), ["align_frames.py", "cell_mask.py", "settings.py", "stage3_preprocess.py", "tiff_io.py"])
        with open(self.scripts / "split_touching.py", "a") as f:
            f.write("# x\n")
        self.assertEqual(self.changed(), [4, 5])

    def test_overrides_classifier_and_input(self):
        self.assertEqual(self.changed(), [])
        self.config["overrides"] = {"split_touching": {"SEED_SPACING_XY_UM": 0.5}}
        self.assertEqual(self.changed(), [4, 5])
        self.config["overrides"] = {"stage5a_track": {"MAX_LINK_UM": 3.0}}
        self.assertEqual(self.changed(), [5])
        self.config["overrides"] = {}
        self.classifier.write_bytes(b"\x89HDF\r\n\x1a\n2")
        self.assertEqual(self.changed(), [4, 5])
        self.movie.write_bytes(b"xx")
        self.assertEqual(self.changed(), [3, 4, 5])

    def test_the_classifier_is_read_from_the_script_or_the_override(self):
        self.assertEqual(fingerprints.classifier_path(self.config), self.classifier)
        self.config["overrides"] = {"stage4_segment": {"CLASSIFIER": "v5.ilp"}}
        self.assertEqual(fingerprints.classifier_path(self.config).name, "v5.ilp")


if __name__ == "__main__":
    unittest.main()
