"""run_pipeline.bash: which stages run, which are skipped, and what is copied. The stages are replaced by small stand-ins."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from helpers import REPO, SCRIPTS

STAND_IN = '''CLASSIFIER = "m.ilp"
RECORDING_CHOICES = ""
import os, sys
from pathlib import Path
words = dict(zip(sys.argv[1::2], sys.argv[2::2]))
movie = words.get("--movie-id") or Path(words["--input"]).name.split(".")[0]
open(os.environ["LOG"], "a").write("{stage} ")
no_signal = "{stage}" == "3" and os.environ.get("NO_SIGNAL")
for ending in {endings}:
    Path(words["--work-dir"], movie + ending).write_text('"qc_status": "FAIL_NO_SIGNAL"' if no_signal else "x")
sys.exit(3 if no_signal else os.environ.get("FAIL") == "{stage}")
'''
FILES = {"stage3_preprocess.py": ("3", ["_mito_norm.tif", "_cell_mask.tif", "_provenance.json"]), "stage4_segment.py": ("4", ["_mito_labels.tif"]),
         "stage5a_track.py": ("5A", ["_tracks.csv"]), "stage5b_profile.py": ("5B", ["_arbor.swc", "_process_0.5um_profile.csv"])}


class TestRunPipeline(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        (self.root / "repo/scripts").mkdir(parents=True)
        for name in ("run_pipeline.bash", "mito_env.bash", "settings.py", "fingerprints.py"):
            shutil.copy(SCRIPTS / name, self.root / "repo/scripts")
        for name, (stage, endings) in FILES.items():
            (self.root / "repo/scripts" / name).write_text(STAND_IN.format(stage=stage, endings=endings))
        shutil.copy(REPO / "pipeline_config.yaml", self.root / "c.yaml")
        for f in ("tools", "models", "raw/y"):
            (self.root / f).mkdir(parents=True)
        (self.root / "tools/activate_mito4d.sh").write_text("")
        (self.root / "models/m.ilp").write_bytes(b"\x89HDF\r\n\x1a\n")
        for movie in ("a", "b"):
            (self.root / f"raw/y/{movie}.ome.tif").write_bytes(b"x")
        (self.root / "list.txt").write_text("y/a.ome.tif\r\n" + f"{self.root}/raw/y/b.ome.tif\n")
        self.work, self.out = self.root / "work/y/a", self.root / "out/y/a"

    def run_task(self, *options, line=1, **env):
        (self.root / "log").write_text("")
        env = {**os.environ, "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}", "MITO_REPO_DIR": f"{self.root}/repo", "LOG": f"{self.root}/log",
               "SLURM_ARRAY_TASK_ID": str(line), "MITO_TOOLS_DIR": f"{self.root}/tools", "MITO_MODELS_DIR": f"{self.root}/models", "MITO_RAW_ROOT": f"{self.root}/raw",
               "MITO_SCRATCH_ROOT": f"{self.root}/work", "MITO_OUTPUT_ROOT": f"{self.root}/out", **env}
        done = subprocess.run(["bash", self.root / "repo/scripts/run_pipeline.bash", self.root / "c.yaml", self.root / "list.txt", *options], env=env, capture_output=True, text=True)
        self.message = done.stdout + done.stderr
        return done.returncode, (self.root / "log").read_text().split()

    def test_all_stages_then_nothing(self):
        self.assertEqual(self.run_task(), (0, ["3", "4", "5A", "5B"]), self.message)
        self.assertEqual(sorted(f.name for f in self.out.iterdir()), ["a_arbor.swc", "a_cell_mask.tif", "a_process_0.5um_profile.csv", "a_provenance.json", "a_tracks.csv"])
        self.assertEqual(self.run_task(), (0, []))
        self.assertEqual(self.run_task("--force", "--stages", "4"), (0, ["4"]))
        self.assertTrue((self.work / "a_mito_norm.tif").exists())                   # nothing is deleted
        self.assertEqual(list((self.root / "work/tmp").iterdir()), [])              # the empty temporary folder is gone

    def test_a_changed_setting_reruns_only_what_depends_on_it(self):
        self.run_task()
        config = self.root / "c.yaml"
        config.write_text(config.read_text().replace("\noverrides:\n", "\noverrides:\n  stage4_segment:\n    FOREGROUND_PROBABILITY: 0.6\n"))
        self.assertEqual(self.run_task(), (0, ["4", "5A", "5B"]))

    def test_when_a_stage_runs_all_later_ones_run(self):
        """Stage 3 writes a new record, and Stage 5 needs what Stage 4 adds to it."""
        self.run_task()
        (self.work / "a_mito_norm.tif").unlink()
        self.assertEqual(self.run_task(), (0, []))                                  # not needed: everything is up to date
        (self.root / "repo/scripts/stage5b_profile.py").write_text(STAND_IN.format(stage="5B", endings=["_arbor.swc"]) + "# new\n")
        self.assertEqual(self.run_task(), (0, ["3", "4", "5A", "5B"]))
        (self.work / "a_mito_norm.tif").unlink()
        self.assertEqual(self.run_task("--stages", "3,5", "--force"), (1, []))
        self.assertIn("Use --stages 3,4,5", self.message)

    def test_without_signal_the_later_stages_are_skipped(self):
        self.assertEqual(self.run_task(line=2, NO_SIGNAL="1"), (3, ["3"]))
        self.assertTrue((self.root / "out/y/b/b_provenance.json").exists())
        self.assertEqual(self.run_task("--stages", "4,5", line=2), (3, []))

    def test_a_failed_repeat_does_not_look_finished(self):
        """The tables of the first run are still there, so only the .done files can tell that they are out of date."""
        self.run_task()
        self.set_haze_radius(9)
        self.assertEqual(self.run_task(NO_SIGNAL="1"), (3, ["3"]))
        self.assertEqual(list(self.work.glob("*.done")), [])

    def test_going_back_to_earlier_settings_after_a_failure_runs_again(self):
        self.run_task()
        before = (self.root / "c.yaml").read_text()
        self.set_haze_radius(9)
        self.assertEqual(self.run_task(FAIL="5B"), (1, ["3", "4", "5A", "5B"]))
        (self.root / "c.yaml").write_text(before)
        self.assertEqual(self.run_task(), (0, ["3", "4", "5A", "5B"]))

    def set_haze_radius(self, value):
        config = self.root / "c.yaml"
        config.write_text(config.read_text().replace("\noverrides:\n", f"\noverrides:\n  stage3_preprocess:\n    HAZE_RADIUS_PX: {value}\n"))

    def test_later_stages_need_stage_3(self):
        code, ran = self.run_task("--stages", "4,5")
        self.assertEqual((code, ran), (1, []))
        self.assertIn("Run it first", self.message)

    def test_wrong_words_are_refused(self):
        for options in (["--stages", "6"], ["--nonsense"]):
            self.assertEqual(self.run_task(*options), (1, []))
        self.assertEqual(self.run_task(line=9), (1, []))


if __name__ == "__main__":
    unittest.main()
