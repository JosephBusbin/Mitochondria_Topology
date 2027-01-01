#!/usr/bin/env python3
"""
Decide which Slurm jobs a run needs, and with how much memory and time. Called by submit_run.bash.

A run goes through these phases:
  scan        read the microscope files' tables of contents (several jobs), then merge the lists
  extract     save the wanted recordings as OME-TIFF, one job per microscope file, then merge the checksums
  canary      Stage 3 on about ten recordings of all sizes, to measure how much memory and time they really take
  stage3      Stage 3 on all recordings, with requests corrected by the canary
  stage45     Stages 4 and 5
  aggregate   common tables of the run
  retry       failed jobs again, with more memory and time

  plan_run.py plan PHASE --config C --run-dir RUN [options]     prints the jobs as a small bash program
  plan_run.py record | status | extract-list   small helpers for submit_run.bash

Recordings are sorted into size classes. Every class becomes its own set of jobs, with the memory and time that its largest
recording needs. All numbers for this are in pipeline_config.yaml under hpc_run. RUN/run_manifest.json records every job.
Needs only Python itself.
"""

import argparse
import csv
import datetime
import functools
import json
import math
import os
import re
import shlex
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from fingerprints import classifier_path, is_classifier, sha256
from settings import STORAGE, load_config, storage_paths

SCRIPTS = Path(__file__).resolve().parent
EXIT_NO_SIGNAL, EXIT_BAD_CLASSIFIER = 3, 5          # results, not accidents: never tried again
FAILED = ("FAILED", "OUT_OF_MEMORY", "TIMEOUT", "NODE_FAIL", "BOOT_FAIL", "DEADLINE")
SACCT = ["sacct", "-P", "-n", "--units=M", "-o", "JobID,State,ExitCode,Elapsed,MaxRSS", "-j"]
FILE_SIZE_SHARE = 0.55                              # an extracted file is about this share of its uncompressed size


@dataclass
class Recording:
    path: str
    gb: float               # uncompressed
    frames: int
    channels: int
    size_class: str


class Manifest:
    """run_manifest.json: which jobs were sent, with which resources, lists and code."""

    def __init__(self, path):
        self.path = path
        self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.data.setdefault("jobs", {})
        self.data.setdefault("phases", {})

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(json.dumps(self.data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, self.path)

    def jobs(self, phase):
        return {name: job for name, job in self.data["jobs"].items() if job["phase"] == phase}


class Run:
    """One run and the program being written for it."""

    def __init__(self, args):
        self.config_file, self.folder, self.dry = Path(args.config).resolve(), Path(args.run_dir).resolve(), args.dry_run
        self.config = load_config(self.config_file)
        self.slurm = self.config["hpc_run"]
        self.state = self.folder / "dryrun" if self.dry else self.folder
        self.logs = Path(self.slurm["log_root"] or f"/sciclone/scr30/{os.environ.get('USER', '')}/mito_logs") / self.folder.name
        self.manifest = Manifest(self.state / "run_manifest.json")
        data = self.manifest.data
        if self.dry:                                # plan as if after the jobs that were really sent
            sent = Manifest(self.folder / "run_manifest.json").data
            data["jobs"].update(sent["jobs"])
            data["phases"].update(sent["phases"])
        self.raw_root = args.raw_root or os.environ.get("MITO_RAW_ROOT") or data.get("raw_root", "")
        self.inventory = read_inventory(self.folder / "scan" / "merged" / "sld_4d_inventory.csv")
        self.labels = [s for s in args.labels.split(",") if s] if args.labels else self.slurm["collector"]["extract_labels"]
        self.program = []
        self.describe_code(args.phase)

    def describe_code(self, phase):
        """Which code and settings each phase was planned with, so that a run over several commits can be traced."""
        git = lambda *words: ask(["git", "-C", str(SCRIPTS.parent), *words])
        now = {"git_sha": (git("rev-parse", "HEAD") or "nogit").strip(),
               "git_uncommitted": [line for line in (git("status", "--porcelain") or "").splitlines() if line.strip()],
               "git_diff_sha256": sha256(diff.encode()) if (diff := git("diff", "HEAD")) else "",
               "config_sha256": sha256(self.config_file.read_bytes())}
        time = timestamp()
        data = self.manifest.data
        data.setdefault("created", time)
        data.setdefault("provenance_history", []).append({"phase": phase, "time": time, **now})
        data.update(now, updated=time, run_id=self.folder.name, run_dir=str(self.folder), repo=str(SCRIPTS.parent), config_path=str(self.config_file),
                    log_dir=str(self.logs), raw_root=self.raw_root, dry_run=self.dry)

    def note(self, text):
        self.program.append(f"note {shlex.quote(text)}")

    def make_folders(self, *folders):
        self.program.append("ensure_dir " + " ".join(shlex.quote(str(f)) for f in folders))

    def job_name(self, *parts):
        return "_".join([self.slurm["job_name_prefix"], self.folder.name, *parts])

    def submit(self, name, phase, task, partition, cpus, mem_gb, minutes, tasks=0, at_once=0, exclude=(), after=None, **info):
        """
        One sbatch command. tasks: size of a job array; at_once: how many of them may run together.
        after: (kind, job ids), for example ("afterany", ["123"]). @@name@@ stands for a job of this program.
        """
        array = f"1-{tasks}%{at_once}" if tasks else ""
        self.write_job(name, task, partition, cpus, mem_gb, minutes, array, exclude, after)
        self.manifest.data["jobs"][name] = {
            "phase": phase, "task": task, "partition": partition, "cpus": cpus, "mem_gb": mem_gb, "time_min": minutes, "n_tasks": tasks or 1,
            "array": array, "throttle": at_once, "exclude": list(exclude), "job_id": "", "retries": [], **info}

    def write_job(self, name, task, partition, cpus, mem_gb, minutes, array, exclude, after):
        log = f"{self.logs}/{'%x_%A_%a' if array else '%x_%j'}"
        largest = max((node.gb for node in nodes_of(partition) if node.name not in exclude), default=None)
        if largest is not None and mem_gb > largest:
            self.note(f"[WARN] {name} asks for {mem_gb} GB, but no node of {partition} has more than {largest} GB: it would never start")
        paths = storage_paths()         # named one by one, because some sbatch programs hand no variables on
        variables = [f"MITO_REPO_DIR={SCRIPTS.parent}", f"MITO_RUN_DIR={self.folder}", *(f"{name}={paths[name]}" for name in STORAGE)]
        options = [f"--job-name={name}", f"--partition={partition}", "--nodes=1", "--ntasks=1", f"--cpus-per-task={cpus}", f"--mem={mem_gb}G",
                   f"--time={slurm_time(minutes)}", *([f"--array={array}"] if array else []), f"--output={log}.out", f"--error={log}.err",
                   *([f"--exclude={','.join(exclude)}"] if exclude else []), f"--export=ALL,{','.join(variables)}"]
        if after:
            kind, ids = after
            waiting = [i for i in ids if i.startswith("@@")] + still_in_queue(ids)
            if waiting:                             # Slurm refuses to wait for a job that it no longer knows
                options.append(f"--dependency={kind}:{':'.join(waiting)}")
        self.program.append(" ".join(shlex.quote(word) for word in ["submit", name, *options, *task]))

    def own_task(self, step, **options):
        """A task that is carried out by submit_run.bash itself."""
        words = [str(SCRIPTS / "submit_run.bash"), f"__{step}", "--run-dir", str(self.folder)]
        for name, value in options.items():
            if value:
                words += [f"--{name.replace('_', '-')}", str(value)]
        return words


# ---------------------------------------------------------------- phases

def plan_scan(run, args):
    if not args.source_dir:
        sys.exit("[ERROR] scan needs --source-dir")
    source = Path(args.source_dir).resolve()
    files = sorted(set(read_list(args.file_list))) if args.file_list else \
        sorted(str(p) for p in source.rglob("*") if p.is_file() and p.suffix.lower() in (".sld", ".sldy"))
    if not files:
        run.note("no .sld or .sldy files found: nothing to submit")
        return
    listed = run.state / "scan" / "scan_files.txt"
    write_list(listed, files)
    shards = min(run.slurm["max_array_size"], math.ceil(len(files) / run.slurm["collector"]["files_per_scan_shard"]))
    plasmids, overrides = (str(Path(p).resolve()) if p else None for p in (args.plasmid_csv, args.mito_overrides))
    run.manifest.data["phases"]["scan"] = {"source_dir": str(source), "n_files": len(files), "n_shards": shards, "plasmid_csv": plasmids, "mito_overrides": overrides}

    need = run.slurm["scan"]
    at_once = min(run.slurm["scan_throttle"], shards)
    run.note(f"scan: {len(files)} files in {shards} jobs, at most {at_once} at once")
    run.make_folders(run.logs, run.folder / "scan" / "shards", run.folder / "scan" / "merged")
    name = run.job_name("scan")
    run.submit(name, "scan", run.own_task("scan", source_dir=source, file_list=listed, shards=shards, raw_root=run.raw_root, config=run.config_file,
                                          plasmid_csv=plasmids, mito_overrides=overrides),
               run.slurm["primary_partition"], need["cpus"], need["mem_gb"], minutes_of(need["time"]), shards, at_once, list=str(listed))
    merge = run.job_name("merge")
    submit_merge(run, merge, "scan", shards, [f"@@{name}@@"])
    if args.chain_extract:
        # Which files hold recordings is not known yet: ask for a job for each file. Those without work end at once
        submit_extract(run, source, len(files), minutes_of(run.slurm["extract"]["time_unknown"]), [f"@@{merge}@@"])


def plan_merge(run, args):
    """Merge the scan again, after some of its jobs were repeated."""
    scan = run.manifest.data["phases"].get("scan") or sys.exit("[ERROR] no scan in this run yet")
    again = sum("merge_rerun" in name for name in run.manifest.jobs("merge")) + 1
    run.make_folders(run.logs)
    submit_merge(run, run.job_name("merge_rerun", str(again)), "scan", scan["n_shards"], ids_of(run.manifest.jobs("scan")))


def submit_merge(run, name, what, shards, after):
    need = run.slurm["merge"]
    labels = ",".join(run.labels) if what == "scan" else None
    run.submit(name, "merge", run.own_task("merge", phase=what, shards=shards, raw_root=run.raw_root, config=run.config_file, labels=labels),
               run.slurm["primary_partition"], need["cpus"], need["mem_gb"], minutes_of(need["time"]), after=("afterany", after))


def plan_extract(run, args):
    source = args.source_dir or (run.manifest.data["phases"].get("scan") or {}).get("source_dir") or sys.exit("[ERROR] extract needs --source-dir")
    if not run.inventory:
        sys.exit(f"[ERROR] no merged inventory in {run.folder}/scan/merged: run 'scan' first")
    gb = wanted_files(run.inventory, run.labels)
    if not gb:
        run.note("extract: no recordings with a wanted label")
        return
    if not run.dry:
        write_list(run.folder / "extract" / "extract_files.txt", sorted(gb))
    need, largest = run.slurm["extract"], max(gb.values())
    minutes = max(run.slurm["model"]["min_time_min"], (need["sec_base"] + need["sec_per_gb"] * largest) * run.slurm["model"]["time_factor"] / 60)
    run.note(f"extract: {len(gb)} files, {sum(gb.values()):.1f} GB, the largest {largest:.2f} GB")
    submit_extract(run, Path(source).resolve(), len(gb), minutes, ids_of({n: j for n, j in run.manifest.jobs("merge").items() if "_extract_merge" not in n}))


def submit_extract(run, source, count, minutes, after):
    need, scan = run.slurm["extract"], run.manifest.data["phases"].get("scan") or {}
    listed, at_once = run.folder / "extract" / "extract_files.txt", min(run.slurm["extract_throttle"], count)
    run.make_folders(run.logs, run.folder / "extract" / "shards", run.raw_root)
    name = run.job_name("extract")
    run.submit(name, "extract", run.own_task("extract", source_dir=source, file_list=listed, shards=count, raw_root=run.raw_root, config=run.config_file,
                                             plasmid_csv=scan.get("plasmid_csv"), mito_overrides=scan.get("mito_overrides")),
               run.slurm["primary_partition"], need["cpus"], need["mem_gb"], minutes, count, at_once, after=("afterok", after), list=str(listed))
    submit_merge(run, run.job_name("extract", "merge"), "extract", count, [f"@@{name}@@"])


def plan_canary(run, args):
    recordings = choose_canary(find_recordings(run, args), run.slurm["canary_size"])
    run.manifest.data["phases"]["canary"] = {"movies": [r.path for r in recordings]}
    submit_stage3(run, "canary", recordings)
    run.note("then: check them (scripts/quality_report.py), train ilastik on the good ones, and go on with 'stage3'")


def plan_stage3(run, args):
    if not args.no_refit:
        learn_from_canary(run, args)
    recordings = find_recordings(run, args)
    run.manifest.data["phases"]["stage3"] = {"n_movies": len(recordings)}
    submit_stage3(run, "stage3", recordings)
    run.note("then: 'stage45', once ilastik is trained")


def submit_stage3(run, phase, recordings):
    cpus, sizes, jobs = run.slurm["model"]["stage3_cpus"], run.slurm["size_classes"], []
    for size in sizes["names"]:
        members = sorted((r for r in recordings if r.size_class == size), key=lambda r: r.path)
        partition = run.slurm["large_partition"] if size == sizes["large_class"] else run.slurm["primary_partition"]
        step = run.slurm["max_array_size"]
        jobs += [(size, i // step + 1, partition, members[i:i + step]) for i in range(0, len(members), step)]
    at_once, exclude = share_partitions(run, [(partition, len(members)) for _, _, partition, members in jobs], cpus)
    canary = ids_of(run.manifest.jobs("canary")) if phase == "stage3" else []
    for (size, chunk, partition, members), limit in zip(jobs, at_once):
        listed = run.state / "lists" / f"{phase}_{size}_c{chunk}.txt"
        write_list(listed, [r.path for r in members])
        mem_gb, minutes = largest_need(run, members, need_stage3)
        run.note(f"{phase} size {size}: {len(members)} recordings, {min(r.gb for r in members):.2f} to {max(r.gb for r in members):.2f} GB")
        run.submit(run.job_name(phase, size, f"c{chunk}"), phase, pipeline_task(run, listed, "3"), partition, cpus, mem_gb, minutes, len(members), limit,
                   exclude[partition], ("afterany", canary), size_class=size, chunk=chunk, list=str(listed), stages="3")


def plan_stage45(run, args):
    """
    One set of jobs for each set of Stage 3, waiting for all of it. Waiting recording by recording would be quicker, but Slurm
    forgets finished jobs after a few minutes and then cancels what still waits for them.
    """
    stage3 = run.manifest.jobs("stage3") or sys.exit("[ERROR] run 'stage3' first")
    classifier = classifier_path(run.config)
    if not is_classifier(classifier):
        if not run.dry:
            sys.exit(f"[ERROR] no trained classifier at {classifier}")
        run.note(f"[WARN] no trained classifier at {classifier}: --execute will refuse")

    cpus = run.slurm["model"]["stage45_cpus"]
    running = set(still_in_queue(ids_of(stage3)))
    busy = Counter()
    for job in stage3.values():
        if job["job_id"] in running:
            busy[job["partition"]] += job["throttle"] * job["cpus"]
    wanted = [(job["partition"], job["n_tasks"]) for job in stage3.values()]
    now, exclude = share_partitions(run, wanted, cpus, busy)
    later, _ = share_partitions(run, wanted, cpus, quiet=True)
    limits = dict(zip(stage3, zip(now, later)))
    for name, job in sorted(stage3.items()):
        mem_gb, minutes = largest_need(run, recordings_of(run, read_list(job["list"]))[0], need_stage45)
        new, (limit, final) = name.replace("_stage3_", "_stage45_", 1), limits[name]
        run.note(f"stage45 size {job['size_class']}: {job['n_tasks']} recordings")
        run.submit(new, "stage45", pipeline_task(run, job["list"], "4,5"), job["partition"], cpus, mem_gb, minutes, job["n_tasks"], limit, exclude[job["partition"]],
                   ("afterany", [job["job_id"]]), size_class=job["size_class"], chunk=job["chunk"], list=job["list"], stages="4,5", pair=name)
        if final > limit:
            run.note(f"  when Stage 3 has finished, more may run: scontrol update JobId=$(squeue -h -u $USER -n {new} -o %F | head -1) ArrayTaskThrottle={final}")


def plan_aggregate(run, args):
    need = run.slurm["aggregate"]
    run.make_folders(run.logs)
    run.submit(run.job_name("aggregate"), "aggregate", run.own_task("aggregate", config=run.config_file), run.slurm["primary_partition"], need["cpus"], need["mem_gb"],
               minutes_of(need["time"]), after=("afterany", ids_of(run.manifest.jobs("stage45"))))


def plan_retry(run, args):
    """The failed tasks of a phase again, with more memory and time each time."""
    jobs = run.manifest.jobs(args.retry_phase) or sys.exit(f"[ERROR] no jobs of phase {args.retry_phase} in this run")
    text = ask_sacct(args, ids_of(run.manifest.data["jobs"]))
    factor, most = run.slurm["retry_factor"], run.slurm["max_retries"]
    for name, job in sorted(jobs.items()):
        states = latest_task_states(job, text)
        stage3 = run.manifest.data["jobs"].get(job.get("pair"))
        failed = [i for i, s in sorted(states.items()) if should_retry(s, latest_task_states(stage3, text).get(i) if stage3 else None)]
        attempt = len(job["retries"]) + 1
        if not failed or attempt > most:
            run.note(f"{name}: " + (f"{len(failed)} still fail after {most} retries. Look at the logs" if failed else "nothing to retry"))
            continue
        new, tasks = f"{name}_r{attempt}", as_ranges(failed)
        mem_gb, minutes = math.ceil(job["mem_gb"] * factor ** attempt), job["time_min"] * factor ** attempt
        run.note(f"{name}: retry {attempt} of {most} for {len(failed)} tasks (" + ", ".join(f"{s} {n}" for s, n in sorted(Counter(states[i]["state"] for i in failed).items())) + ")")
        run.make_folders(run.logs)
        after = [r["job_id"] for r in stage3["retries"] if r["job_id"]] if stage3 else []
        run.write_job(new, job["task"], job["partition"], job["cpus"], mem_gb, minutes, f"{tasks}%{min(len(failed), job['throttle'] or len(failed))}",
                      job["exclude"], ("afterany", after))
        job["retries"].append({"name": new, "job_id": "", "indices": tasks, "mem_gb": mem_gb, "time_min": minutes, "attempt": attempt})


def should_retry(task, stage3_task):
    if task["state"] == "FAILED":
        return task["exit"] not in (EXIT_NO_SIGNAL, EXIT_BAD_CLASSIFIER)
    if task["state"] == "CANCELLED":                # never started, because its Stage 3 had failed; that has been repeated since
        return task["elapsed_s"] == 0 and bool(stage3_task) and stage3_task["state"] == "COMPLETED"
    return task["state"] in FAILED


PHASES = {"scan": plan_scan, "merge": plan_merge, "extract": plan_extract, "canary": plan_canary, "stage3": plan_stage3, "stage45": plan_stage45,
          "aggregate": plan_aggregate, "retry": plan_retry}


# ---------------------------------------------------------------- memory and time

def need_stage3(recording, model):
    """(GB, seconds)"""
    return model["stage3_mem_gb_per_gb"] * recording.gb + model["stage3_mem_gb_base"], model["stage3_sec_per_gb"] * recording.gb


def need_stage45(recording, model):
    """(GB, seconds). ilastik and the splitting see only one channel; ilastik gets no faster beyond a few cores."""
    cpus, frames, channels = model["stage45_cpus"], recording.frames or model["default_size_t"], recording.channels or model["default_size_c"]
    channel_gb, workers, useful = recording.gb / channels, min(cpus, frames), model["ilastik_thread_saturation"]
    seconds = (model["ilastik_sec_per_channel_gb"] * channel_gb * useful / min(cpus, useful)
               + model["watershed_sec_per_channel_gb"] * channel_gb * math.ceil(frames / workers) / frames + model["stage5_sec"])
    memory = model["stage45_mem_gb_per_gb"] * recording.gb + model["stage45_mem_gb_base"] + workers * model["stage45_mem_per_worker_frame"] * channel_gb / frames
    return memory, seconds


def largest_need(run, recordings, need):
    """Whole GB and minutes to ask for, with the safety factors of the config and what the canary taught."""
    model, learned = run.slurm["model"], run.manifest.data.get("model_refit") or {}
    needs = [need(r, model) for r in recordings] or [(0, 0)]
    memory = max(gb for gb, _ in needs) * learned.get("mem_scale", 1) * model["mem_factor"]
    minutes = max(seconds for _, seconds in needs) * learned.get("time_scale", 1) * model["time_factor"] / 60
    return math.ceil(max(model["min_mem_gb"], memory)), math.ceil(max(model["min_time_min"], minutes))


def learn_from_canary(run, args):
    """Compare what the canary used with what was predicted, and correct all later requests by the worst case."""
    canary, model = run.manifest.jobs("canary"), run.slurm["model"]
    if [i for i in still_in_queue(ids_of(canary)) if i.isdigit()]:
        run.note("[WARN] the canary has not finished: only its finished recordings are used. Better wait, and then plan again")
    text = ask_sacct(args, ids_of(canary))
    memory, time = [], []
    for job in canary.values():
        listed = read_list(job["list"]) if Path(job["list"]).exists() else []
        by_path = {r.path: r for r in recordings_of(run, listed)[0]}
        for (job_id, index), task in parse_sacct(text).items():
            finished = task["state"] == "COMPLETED" or (task["state"] == "FAILED" and task["exit"] == EXIT_NO_SIGNAL)
            recording = by_path.get(listed[index - 1]) if job_id == job["job_id"] and index <= len(listed) else None
            if finished and recording and recording.gb > 0:
                gb, seconds = need_stage3(recording, model)
                memory += [task["maxrss_mb"] / 1024 / gb] if task["maxrss_mb"] else []
                time += [task["elapsed_s"] / seconds] if task["elapsed_s"] else []
    if not memory and not time:
        run.note("no measurements from the canary: the requests stay as in the config")
        return
    limited = lambda ratios: round(min(model["refit_max_scale"], max(model["refit_min_scale"], max(ratios))), 3) if ratios else 1.0
    learned = {"mem_scale": limited(memory), "time_scale": limited(time), "n_tasks_used": max(len(memory), len(time)), "fitted": timestamp()}
    run.manifest.data["model_refit"] = learned
    run.note(f"learned from {learned['n_tasks_used']} canary recordings: memory x {learned['mem_scale']}, time x {learned['time_scale']}")


def share_partitions(run, jobs, cpus, busy=None, quiet=False):
    """
    How many tasks of each job array may run at once: together no more than footprint_fraction of a partition's cores, shared by
    the number of tasks. jobs: [(partition, tasks)]. Also returns the nodes to leave out, by partition.
    """
    limits, exclude = [0] * len(jobs), {}
    for partition in sorted({p for p, _ in jobs}):
        cores, exclude[partition] = partition_size(run, partition)
        allowed = cores * run.slurm["footprint_fraction"]
        tasks_at_once = max(1, int((math.floor(allowed) - busy[partition]) // cpus) if busy else int(allowed // cpus))
        members = [i for i, (p, _) in enumerate(jobs) if p == partition]
        total = sum(jobs[i][1] for i in members)
        for i in members:
            limits[i] = max(1, min(jobs[i][1], tasks_at_once * jobs[i][1] // total))
        if not quiet:
            run.note(f"partition {partition}: {cores} cores, of which this run may use {run.slurm['footprint_fraction']:.0%}: {tasks_at_once} tasks at once")
    return limits, exclude


def partition_size(run, partition):
    """(cores, nodes to leave out). GPU nodes are left to those who need them."""
    without_gpu = partition == run.slurm["large_partition"] and run.slurm["large_exclude_gpu_nodes"]
    nodes = nodes_of(partition)
    if not nodes:
        return run.slurm["partition_cores_fallback"][partition], run.slurm["large_gpu_nodes_fallback"] if without_gpu else []
    gpu = sorted(node.name for node in nodes if node.gpu) if without_gpu else []
    return sum(node.cores for node in nodes if node.name not in gpu), gpu


class Node(NamedTuple):
    name: str
    cores: int
    gb: int
    gpu: bool


@functools.cache
def nodes_of(partition):
    """What Slurm says about a partition's nodes; nothing if it does not answer."""
    nodes = {}
    for line in (ask(["sinfo", "-h", "-N", "-p", partition, "-o", "%N|%c|%m|%f|%G"]) or "").splitlines():
        name, cores, mb, features, devices = line.strip().split("|")
        nodes[name] = Node(name, int(cores), int(mb.rstrip("+")) // 1024, "gpu" in features.lower().split(",") or devices.lower().startswith("gpu"))
    return list(nodes.values())


# ---------------------------------------------------------------- recordings

def find_recordings(run, args):
    """The recordings to process: from --movie-list, else from the scan."""
    listed = Path(args.movie_list) if args.movie_list else run.folder / "scan" / "merged" / "movie_list.txt"
    if not listed.exists():
        sys.exit(f"[ERROR] {listed} not found: give --movie-list")
    if args.inventory or not run.inventory:
        run.inventory = read_inventory(Path(args.inventory) if args.inventory else listed.parent / "sld_4d_inventory.csv")
    recordings, missing, unwanted = recordings_of(run, read_list(listed), run.labels)
    run.note(f"{listed}: {len(recordings)} recordings; {len(missing)} not on disk, {unwanted} without a wanted label")
    for path in missing[:5]:
        run.note(f"  missing: {path}")
    return recordings


def recordings_of(run, entries, labels=None):
    """(recordings, missing files, number without a wanted label). Sizes come from the inventory, else from the file."""
    known = {row["extracted_ometiff_relpath"]: row for row in run.inventory if row.get("extracted_ometiff_relpath")}
    sizes, found, missing, unwanted = run.slurm["size_classes"], [], [], 0
    for entry in entries:
        path = os.path.join(run.raw_root, entry)    # a full path stays as it is
        row = known.get(entry) or next((r for name, r in known.items() if path.endswith("/" + name)), None)
        if row and labels is not None and not wanted(row, labels):
            unwanted += 1
        elif not os.path.exists(path):
            missing.append(path)
        else:
            gb = float(row["estimated_uncompressed_gb"] or 0) if row else round(os.path.getsize(path) / 1024 ** 3 / FILE_SIZE_SHARE, 4)
            size_class = sizes["names"][sum(gb >= edge for edge in sizes["edges_gb"])]
            found.append(Recording(path, gb, int(row["size_t"] or 0) if row else 0, int(row["size_c"] or 0) if row else 0, size_class))
    return found, missing, unwanted


def choose_canary(recordings, count):
    """About `count` recordings spread over all sizes, always with the largest of each class: it decides the request."""
    classes = {}
    for r in sorted(recordings, key=lambda r: (r.gb, r.path)):
        classes.setdefault(r.size_class, []).append(r)
    count = max(count, len(classes))
    shares = {size: max(1, round(count * len(members) / len(recordings))) for size, members in classes.items()}
    while sum(shares.values()) > count:
        shares[max(shares, key=lambda size: (shares[size], size))] -= 1
    chosen = []
    for size, members in sorted(classes.items()):
        n, last = min(shares[size], len(members)), len(members) - 1
        chosen += [members[i] for i in (sorted({round(k * last / (n - 1)) for k in range(n)}) if n > 1 else [last])]
    return chosen


def wanted_files(inventory, labels):
    """{microscope file: GB of its wanted recordings}"""
    gb = {}
    for row in inventory:
        if row["is_4d_timelapse"].strip().lower() == "true" and wanted(row, labels):
            gb[row["sld_path"]] = gb.get(row["sld_path"], 0) + float(row["estimated_uncompressed_gb"] or 0)
    return gb


def wanted(row, labels):
    """Without a label the name filter was off, and everything is wanted."""
    return not row.get("mito_label") or row["mito_label"] in labels


def pipeline_task(run, listed, stages):
    return [str(SCRIPTS / "run_pipeline.bash"), str(run.config_file), str(listed), "--stages", stages]


# ---------------------------------------------------------------- Slurm

def ask(command):
    """What the command prints, or None if it fails."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def ask_sacct(args, ids):
    if args.sacct_file:
        return Path(args.sacct_file).read_text()
    ids = [i for i in ids if not i.startswith("DRY_")]
    return (ask([*SACCT, ",".join(ids)]) or "") if ids else ""


def ids_of(jobs):
    return [i for job in jobs.values() for i in (job.get("job_id"), *(r.get("job_id") for r in job.get("retries", []))) if i]


def still_in_queue(ids):
    """Those that are waiting or running. The stand-ins of a dry run count too."""
    real = [i for i in ids if i.isdigit()]
    alive = set((ask(["squeue", "-h", "-j", ",".join(real), "-o", "%F"]) or "").split()) if real else set()
    return [i for i in ids if i.startswith("DRY_") or i in alive]


def parse_sacct(text):
    """{(job id, task number): state, exit code, run time and highest memory}"""
    tasks = {}
    for line in text.splitlines():
        words = line.strip().split("|")
        found = re.fullmatch(r"(\d+)_(\d+)(\.\w+)?", words[0])
        if not found or len(words) < 4:
            continue
        task = tasks.setdefault((found[1], int(found[2])), {"state": "", "exit": 0, "elapsed_s": 0.0, "maxrss_mb": 0.0})
        if not found[3]:                            # the line of the task itself; memory is in the lines of its steps
            task.update(state=words[1].split()[0], exit=int(words[2].split(":")[0]), elapsed_s=minutes_of(words[3]) * 60)
        if len(words) > 4 and words[4].endswith("M"):
            task["maxrss_mb"] = max(task["maxrss_mb"], float(words[4][:-1]))
    return tasks


def latest_task_states(job, sacct_text):
    """{task number: its record}, from the last time it ran."""
    tasks, states = parse_sacct(sacct_text), {}
    for job_id in ids_of({"": job}):
        states.update({index: task for (i, index), task in tasks.items() if i == job_id and task["state"]})
    return states


def as_ranges(numbers):
    """[1, 2, 3, 7] -> "1-3,7", as Slurm writes it."""
    ranges = []
    for n in sorted(numbers):
        if ranges and n == ranges[-1][1] + 1:
            ranges[-1][1] = n
        else:
            ranges.append([n, n])
    return ",".join(f"{a}-{b}" if a != b else str(a) for a, b in ranges)


def slurm_time(minutes):
    days, rest = divmod(math.ceil(minutes), 24 * 60)
    return (f"{days}-" if days else "") + f"{rest // 60:02d}:{rest % 60:02d}:00"


def minutes_of(text):
    """From D-HH:MM:SS, HH:MM:SS or MM:SS."""
    days, _, clock = text.rpartition("-")
    parts = [float(p) for p in clock.split(":")]
    hours, minutes, seconds = [0.0] * (3 - len(parts)) + parts
    return int(days or 0) * 1440 + hours * 60 + minutes + seconds / 60


# ---------------------------------------------------------------- lists

def read_inventory(path):
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_list(path):
    """One entry per line; empty lines and lines with # are skipped."""
    lines = (line.strip() for line in Path(path).read_text(encoding="utf-8-sig").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def write_list(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{entry}\n" for entry in entries), encoding="utf-8")


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


# ---------------------------------------------------------------- commands

def plan(args):
    run = Run(args)
    PHASES[args.phase](run, args)
    run.manifest.save()
    run.note(f"record of the run: {run.manifest.path}")
    print("\n".join(run.program))


def record(args):
    """Store the number that Slurm gave a job."""
    manifest = Manifest(Path(args.manifest))
    for name, job in manifest.data["jobs"].items():
        for entry in (job, *job.get("retries", [])):
            if entry.get("name", name) == args.name:
                entry.update(job_id=args.job_id, submitted=timestamp())
                manifest.save()
                return
    sys.exit(f"[ERROR] {args.name} is not in {args.manifest}")


def status(args):
    """How many tasks of every job are in which state."""
    folder = Path(args.run_dir)
    names = {}
    for name, job in Manifest(folder / "run_manifest.json").data["jobs"].items():
        names.update({entry["job_id"]: entry.get("name", name) for entry in (job, *job.get("retries", [])) if entry.get("job_id", "").isdigit()})
    if not names:
        print("no jobs have been submitted in this run")
        return
    states = {}
    answer = ask(["sacct", "-X", "-P", "-n", "-o", "JobID,State,ExitCode", "-j", ",".join(names)])
    if answer is None:
        sys.exit("[ERROR] sacct does not answer. Try again later")
    for line in answer.splitlines():
        job, state, code = line.strip().split("|")[:3]
        waiting = re.search(r"\[(.+?)(%\d+)?\]", job)    # tasks that have not started share one line, such as 123_[5-40%20]
        ends = [part.split("-") for part in waiting[1].split(",")] if waiting else [["1"]]
        meaning = {"3": "NO SIGNAL (exit 3)", "5": "BAD CLASSIFIER (exit 5)"}.get(code.split(":")[0]) if state == "FAILED" else None
        states.setdefault(names[re.split(r"[_.]", job)[0]], Counter())[meaning or state.split()[0]] += sum(int(e[-1]) - int(e[0]) + 1 for e in ends)
    for name, counts in sorted(states.items()):
        print(f"{name:<48} " + ", ".join(f"{state} {n}" for state, n in sorted(counts.items())))


def extract_list(args):
    """After the scan: write down which microscope files hold wanted recordings."""
    folder = Path(args.run_dir)
    labels = args.labels.split(",") if args.labels else load_config(args.config)["hpc_run"]["collector"]["extract_labels"]
    files = wanted_files(read_inventory(folder / "scan" / "merged" / "sld_4d_inventory.csv"), labels)
    write_list(folder / "extract" / "extract_files.txt", sorted(files))
    print(f"{len(files)} files with wanted recordings, {sum(files.values()):.1f} GB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plan")
    p.set_defaults(do=plan)
    p.add_argument("phase", choices=PHASES)
    p.add_argument("--config", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    for name, text in {"raw-root": "folder of the OME-TIFFs", "source-dir": "scan, extract: folder of the microscope files", "file-list": "scan: only these files",
                       "plasmid-csv": "scan: the lab's plasmid table", "mito-overrides": "scan: corrections of labels", "labels": "labels that are wanted, with commas",
                       "movie-list": "canary, stage3: only these recordings", "inventory": "canary, stage3: table with their sizes",
                       "sacct-file": "stage3, retry: saved output of sacct"}.items():
        p.add_argument(f"--{name}", help=text)
    p.add_argument("--chain-extract", action="store_true", help="scan: extract right afterwards")
    p.add_argument("--no-refit", action="store_true", help="stage3: do not learn from the canary")
    p.add_argument("--retry-phase", choices=["scan", "extract", "canary", "stage3", "stage45"])
    for name, function, options in (("record", record, ("manifest", "name", "job-id")), ("status", status, ("run-dir",)),
                                    ("extract-list", extract_list, ("config", "run-dir"))):
        p = commands.add_parser(name, help=function.__doc__)
        p.set_defaults(do=function)
        for option in options:
            p.add_argument(f"--{option}", required=True)
        if name == "extract-list":
            p.add_argument("--labels")
    args = parser.parse_args()
    args.do(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
