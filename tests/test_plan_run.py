"""Which jobs a run gets, with which resources, and what is tried again."""
import csv
import json
import os
import subprocess
import tempfile
import types
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from helpers import REPO, SCRIPTS
import plan_run as pr
from settings import STORAGE, load_config

MODEL = load_config(REPO / "pipeline_config.yaml")["hpc_run"]["model"]
COLUMNS = ["extracted_ometiff_relpath", "sld_path", "estimated_uncompressed_gb", "size_t", "size_c", "mito_label", "is_4d_timelapse"]


def recording(gb, frames=20, channels=2, size="S", name=None):
    return pr.Recording(name or f"/r/{gb}.ome.tif", gb, frames, channels, size)


class TestRequests(unittest.TestCase):
    def test_need_grows_with_size(self):
        for need in (pr.need_stage3, pr.need_stage45):
            (small_gb, small_s), (large_gb, large_s) = need(recording(1), MODEL), need(recording(4), MODEL)
            self.assertTrue(large_gb > small_gb and large_s > small_s)

    def test_the_largest_recording_decides_and_the_canary_corrects(self):
        run = types.SimpleNamespace(slurm={"model": MODEL}, manifest=types.SimpleNamespace(data={}))
        memory, minutes = pr.largest_need(run, [recording(1), recording(4)], pr.need_stage3)
        self.assertGreaterEqual(memory, pr.need_stage3(recording(4), MODEL)[0] * MODEL["mem_factor"])
        run.manifest.data["model_refit"] = {"mem_scale": 2, "time_scale": 3}
        more = pr.largest_need(run, [recording(1), recording(4)], pr.need_stage3)
        self.assertAlmostEqual(more[0] / memory, 2, delta=0.05)
        self.assertAlmostEqual(more[1] / minutes, 3, delta=0.1)

    def test_canary_covers_all_sizes_and_the_largest(self):
        everything = [recording(n / 10, name=f"/s{n}") for n in range(1, 60)] + [recording(3 + n, size="M", name=f"/m{n}") for n in range(4)] + [recording(19, size="L")]
        chosen = pr.choose_canary(everything, 10)
        self.assertLessEqual(len(chosen), 10)
        self.assertEqual({r.size_class for r in chosen}, {"S", "M", "L"})
        for size in "SML":
            self.assertIn(max((r for r in everything if r.size_class == size), key=lambda r: r.gb), chosen)
        self.assertEqual(len(pr.choose_canary(everything[:2], 10)), 2)


class TestSlurm(unittest.TestCase):
    def test_times_and_ranges(self):
        self.assertEqual([pr.slurm_time(m) for m in (10, 59.2, 1500)], ["00:10:00", "01:00:00", "1-01:00:00"])
        self.assertEqual([pr.minutes_of(t) for t in ("1-01:00:00", "00:30:00", "02:30")], [1500, 30, 2.5])
        self.assertEqual(pr.as_ranges([10, 1, 2, 3, 7, 9]), "1-3,7,9-10")

    def test_the_last_attempt_counts(self):
        text = ("7_1|FAILED|1:0|00:01:00|\n7_1.batch|FAILED|1:0|00:01:00|2048M\n7_2|COMPLETED|0:0|00:02:00|\n7_[3-9%2]|PENDING|0:0|00:00:00|\n"
                "8_1|COMPLETED|0:0|00:05:00|\n")
        states = pr.latest_task_states({"job_id": "7", "retries": [{"job_id": "8"}]}, text)
        self.assertEqual({i: s["state"] for i, s in states.items()}, {1: "COMPLETED", 2: "COMPLETED"})
        self.assertEqual(pr.parse_sacct(text)["7", 1]["maxrss_mb"], 2048)

    def test_what_is_tried_again(self):
        task = lambda state, code=0, seconds=60.0: {"state": state, "exit": code, "elapsed_s": seconds}
        self.assertTrue(all(pr.should_retry(task(s), None) for s in ("OUT_OF_MEMORY", "TIMEOUT", "NODE_FAIL")))
        self.assertTrue(pr.should_retry(task("FAILED", 1), None))
        self.assertFalse(any(pr.should_retry(task("FAILED", code), None) for code in (3, 5)))       # no signal, bad classifier
        self.assertFalse(pr.should_retry(task("COMPLETED"), None))
        self.assertTrue(pr.should_retry(task("CANCELLED", seconds=0), task("COMPLETED")))           # Stage 3 has been repeated since
        self.assertFalse(pr.should_retry(task("CANCELLED", seconds=0), task("FAILED", 3)))


class TestWholeRun(unittest.TestCase):
    """submit_run.bash from start to end, with stand-ins for Slurm."""

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.run = self.folder / "scratch/mito_runs/t"
        merged, raw, programs = self.run / "scan/merged", self.folder / "raw/y", self.folder / "bin"
        for f in (merged, raw, programs, self.folder / "src", self.folder / "models"):
            f.mkdir(parents=True)
        rows = []
        for n, (gb, label) in enumerate([(1, "MITO"), (1.5, "MITO"), (3, "MITO"), (20, "MITO"), (1, "NOT_MITO")]):
            (raw / f"m{n}.ome.tif").write_bytes(b"x")
            (self.folder / f"src/f{n}.sld").write_bytes(b"x")
            rows.append([f"y/m{n}.ome.tif", f"{self.folder}/src/f{n}.sld", gb, 20, 2, label, "True"])
        with open(merged / "sld_4d_inventory.csv", "w", newline="") as f:
            csv.writer(f).writerows([COLUMNS, *rows])
        (merged / "movie_list.txt").write_text("".join(f"y/m{n}.ome.tif\n" for n in range(6)))       # m5 was never extracted
        (self.folder / "models/bestman_mito_2d_v4.ilp").write_bytes(b"\x89HDF\r\n\x1a\n")
        config = (REPO / "pipeline_config.yaml").read_text()
        self.assertIn('log_root: ""', config)
        (self.folder / "c.yaml").write_text(config.replace('log_root: ""', f'log_root: "{self.folder}/logs"'))     # the default is a folder of the cluster
        for name, text in {"sinfo": 'case "$*" in *batch*) for i in 1 2 3; do echo "bo$i|20|${NODE_MB:-256000}|x|(null)"; done;; *) echo "hi1|32|${NODE_MB:-256000}|x|(null)"; echo "hi2|32|900000|gpu|gpu:1";; esac',
                           "squeue": 'cat "$FAKE/queue" 2>/dev/null || true', "sacct": 'if [ -f "$FAKE/sacct_down" ]; then exit 1; fi; cat "$FAKE/sacct" 2>/dev/null || true',
                           "sbatch": 'N=$(( $(cat "$FAKE/n" 2>/dev/null || echo 100) + 1 )); echo $N > "$FAKE/n"; echo $N >> "$FAKE/queue"; echo $N'}.items():
            (programs / name).write_text(f"#!/bin/bash\n{text}\n")
            (programs / name).chmod(0o755)

    def submit(self, *words, ok=True):
        env = {**os.environ, "PATH": f"{self.folder}/bin:{os.environ['PATH']}", "FAKE": str(self.folder), "MITO_SCRATCH_ROOT": f"{self.folder}/scratch/work",
               "MITO_RAW_ROOT": f"{self.folder}/raw", "MITO_MODELS_DIR": f"{self.folder}/models"}
        done = subprocess.run(["bash", SCRIPTS / "submit_run.bash", *words, "--run-id", "t", "--no-module", "--config", self.folder / "c.yaml"], env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode == 0, ok, done.stdout + done.stderr)
        return done.stdout + done.stderr

    def manifest(self, folder=""):
        return json.loads((self.run / folder / "run_manifest.json").read_text())

    def test_a_request_that_fits_no_node_is_announced(self):
        self.assertNotIn("no node", self.submit("stage3"))
        with mock.patch.dict(os.environ, NODE_MB="3000"):
            text = self.submit("stage3")
        self.assertIn("[WARN] mito_t_stage3_L_c1", text)
        self.assertIn("no node of hima has more than 2 GB", text)

    def test_a_canary_that_still_runs_is_announced(self):
        self.submit("canary", "--execute")
        self.assertIn("[WARN] the canary has not finished", self.submit("stage3"))
        (self.folder / "queue").write_text("")
        self.assertNotIn("[WARN] the canary has not finished", self.submit("stage3"))

    def test_status_says_when_slurm_does_not_answer(self):
        self.submit("stage3", "--execute")
        (self.folder / "sacct_down").write_text("")
        self.assertIn("sacct does not answer", self.submit("status", ok=False))

    def test_dry_run_sends_nothing(self):
        text = self.submit("scan", "--source-dir", f"{self.folder}/src", "--chain-extract")
        self.assertEqual(text.count("\nsbatch"), 4)
        self.assertIn("--dependency=afterok:DRY_mito_t_merge", text)
        self.assertFalse((self.folder / "n").exists())
        self.assertFalse((self.run / "run_manifest.json").exists())

    def test_phases_wait_for_each_other(self):
        text = self.submit("stage3", "--execute")
        self.assertIn("4 recordings; 1 not on disk, 1 without a wanted label", text)
        jobs = self.manifest()["jobs"]
        self.assertEqual({n: (j["n_tasks"], j["partition"]) for n, j in jobs.items()},
                         {"mito_t_stage3_S_c1": (2, "batch"), "mito_t_stage3_M_c1": (1, "batch"), "mito_t_stage3_L_c1": (1, "hima")})
        self.assertEqual(jobs["mito_t_stage3_L_c1"]["exclude"], ["hi2"])            # the GPU node
        text = self.submit("stage45", "--execute")
        self.assertIn(f"--dependency=afterany:{jobs['mito_t_stage3_S_c1']['job_id']}", text)
        self.assertIn("ArrayTaskThrottle=", text)                                   # Stage 3 still uses part of the allowed cores
        ids = [j["job_id"] for n, j in self.manifest()["jobs"].items() if "stage45" in n]
        text = self.submit("aggregate", "--execute")
        self.assertTrue(all(i in text.split("--dependency=")[1].split()[0] for i in ids))

    def test_every_job_is_told_the_storage_folders(self):
        """Some sbatch programs hand no variables on. A job would then write into the default folders."""
        text = self.submit("scan", "--source-dir", f"{self.folder}/src", "--chain-extract") + self.submit("stage3")
        exports = [line for line in text.splitlines() if "--export=" in line]
        self.assertEqual(len(exports), 4 + 3)
        for line in exports:
            self.assertIn(f"MITO_SCRATCH_ROOT={self.folder}/scratch/work", line)
            self.assertIn(f"MITO_RAW_ROOT={self.folder}/raw", line)
            self.assertTrue(all(f"{name}=" in line for name in STORAGE), line)

    def test_finished_jobs_are_not_waited_for(self):
        self.submit("stage3", "--execute")
        (self.folder / "queue").write_text("")
        self.assertNotIn("--dependency", self.submit("stage45", "--execute"))

    def test_retry_asks_for_more_and_stops_after_two(self):
        self.submit("stage3", "--execute")
        for attempt in (1, 2, 3):
            job = self.manifest()["jobs"]["mito_t_stage3_S_c1"]
            last = job["retries"][-1]["job_id"] if job["retries"] else job["job_id"]
            (self.folder / "sacct").write_text(f"{last}_1|OUT_OF_MEMORY|0:125|00:01:00|\n{last}_2|FAILED|3:0|00:01:00|\n")
            text = self.submit("retry", "--phase", "stage3", "--execute")
            if attempt < 3:
                again = self.manifest()["jobs"]["mito_t_stage3_S_c1"]["retries"][-1]
                self.assertEqual((again["indices"], again["mem_gb"] > job["mem_gb"], again["job_id"].isdigit()), ("1", True, True))
        self.assertIn("still fail after 2 retries", text)

    def test_status(self):
        self.submit("stage3", "--execute")
        job = self.manifest()["jobs"]["mito_t_stage3_S_c1"]["job_id"]
        (self.folder / "sacct").write_text(f"{job}_1|COMPLETED|0:0\n{job}_2|FAILED|3:0\n{job}_[3-5,8%2]|PENDING|0:0\n")
        self.assertIn("COMPLETED 1, NO SIGNAL (exit 3) 1, PENDING 4", self.submit("status"))

    def test_without_a_classifier_nothing_is_sent(self):
        self.submit("stage3", "--execute")
        (self.folder / "models/bestman_mito_2d_v4.ilp").write_bytes(b"")
        self.assertIn("no trained classifier", self.submit("stage45", "--execute", ok=False))
        self.assertIn("--execute will refuse", self.submit("stage45"))

    def test_the_record_shows_the_code_of_every_phase(self):
        self.submit("canary", "--execute")
        self.submit("stage3", "--execute")
        self.assertEqual([p["phase"] for p in self.manifest()["provenance_history"]], ["canary", "stage3"])
        self.assertRegex(self.manifest()["git_sha"], "^[0-9a-f]{40}$")

    def test_wrong_words_are_refused(self):
        for words in (["stage9"], ["retry"], ["stage3", "--nonsense"]):
            self.submit(*words, ok=False)
        self.assertIn("Phases, in this order", subprocess.run(["bash", SCRIPTS / "submit_run.bash", "--help"], capture_output=True, text=True).stdout)


if __name__ == "__main__":
    unittest.main()
