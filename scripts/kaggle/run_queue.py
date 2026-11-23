"""Resumable training queue for Kaggle GPU sessions (D-020).

Runs "<config> <seed>" lines of a queue file with scripts/train.py --device cuda, one process per GPU. A line whose
exact run_id (<name>_s<seed>_<sha>) already has metrics_val.json under --runs-root is skipped, so a later session
can resume from the outputs of an earlier one. A new run is not started when elapsed + estimated run time would
exceed --budget-hours (Kaggle kills a session at 12 h and its /kaggle/working output is then lost). A failed run's
directory is moved to <runs-root>/_failed/ and the queue continues. Status goes to <runs-root>/../queue_status.json.

Usage (inside the kernel, from the code root):
  python scripts/kaggle/run_queue.py --queue configs/train/grid/queues/kaggle_s1.txt --sha <sha> \
      --runs-root results/runs --budget-hours 10 --gpus 0[,1] --logs logs
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# conservative first estimates (hours per run) until a run of the same arch has finished in this session
DEFAULT_EST_H = {"resnet1d_wang": 0.5, "xresnet1d50": 1.0}


@dataclass
class Job:
    config: str
    seed: int
    name: str
    arch: str

    def run_id(self, sha: str) -> str:
        return f"{self.name}_s{self.seed}_{sha}"


@dataclass
class Status:
    done: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
    failed: list = field(default_factory=list)
    not_started: list = field(default_factory=list)
    durations_h: dict = field(default_factory=dict)


def parse_queue(path: Path, root: Path) -> list[Job]:
    """Jobs of a queue file (blank lines and # comments ignored); config paths are relative to ``root``."""
    jobs = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        cfg, seed = line.split()
        y = yaml.safe_load((root / cfg).read_text())
        jobs.append(Job(cfg, int(seed), y["name"], y["model"]["arch"]))
    return jobs


def is_finished(job: Job, runs_root: Path, sha: str) -> bool:
    """True when the exact run_id has metrics_val.json (only this sha counts: CPU runs of 8b0a2aa never do)."""
    return (runs_root / job.run_id(sha) / "metrics_val.json").is_file()


def pending(jobs: list[Job], runs_root: Path, sha: str) -> tuple[list[Job], list[Job]]:
    """(to run, already finished), queue order kept; duplicate lines run once."""
    todo, fin, seen = [], [], set()
    for j in jobs:
        key = (j.name, j.seed)
        if key in seen:
            continue
        seen.add(key)
        (fin if is_finished(j, runs_root, sha) else todo).append(j)
    return todo, fin


def estimate_h(arch: str, durations_h: dict) -> float:
    """Longest finished duration of this arch in the session, else the conservative default."""
    d = durations_h.get(arch, [])
    return max(d) if d else DEFAULT_EST_H.get(arch, 1.0)


def can_start(elapsed_h: float, est_h: float, budget_h: float) -> bool:
    return elapsed_h + est_h <= budget_h


def _move_failed(job: Job, runs_root: Path, sha: str) -> None:
    d = runs_root / job.run_id(sha)
    if d.exists():
        dst = runs_root / "_failed" / f"{d.name}_{int(time.time())}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(d), str(dst))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--sha", required=True, help="code sha (= CODE_SHA = ECGXAI_GIT_SHA)")
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--budget-hours", type=float, required=True)
    ap.add_argument("--gpus", required=True, help="comma-separated CUDA device indices, one process each")
    ap.add_argument("--logs", type=Path, required=True)
    args = ap.parse_args()
    root = Path.cwd()
    t_start = time.time()
    jobs = parse_queue(args.queue, root)
    todo, fin = pending(jobs, args.runs_root, args.sha)
    st = Status(skipped=[j.run_id(args.sha) for j in fin])
    status_path = args.runs_root.parent / "queue_status.json"
    args.logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, ECGXAI_GIT_SHA=args.sha)
    free = [g.strip() for g in args.gpus.split(",")]
    running: dict = {}  # gpu -> (job, Popen, t0, log file)

    def save() -> None:
        status_path.write_text(json.dumps(st.__dict__, indent=1) + "\n")

    for j in fin:
        print(f"[queue] skip {j.run_id(args.sha)} (finished)", flush=True)
    while todo or running:
        while todo and free:
            j = todo[0]
            elapsed = (time.time() - t_start) / 3600
            if not can_start(elapsed, estimate_h(j.arch, st.durations_h), args.budget_hours):
                print(f"[queue] budget: not starting {j.run_id(args.sha)} (elapsed {elapsed:.2f} h)", flush=True)
                st.not_started += [x.run_id(args.sha) for x in todo]
                todo = []
                break
            todo.pop(0)
            gpu = free.pop(0)
            log = open(args.logs / f"{j.run_id(args.sha)}.log", "w")  # noqa: SIM115 - closed when the job ends
            cmd = [sys.executable, "scripts/train.py", "--config", j.config, "--seed", str(j.seed), "--device", "cuda"]
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env | {"CUDA_VISIBLE_DEVICES": gpu})
            running[gpu] = (j, p, time.time(), log)
            print(f"[queue] start {j.run_id(args.sha)} on GPU {gpu}", flush=True)
        time.sleep(5)
        for gpu, (j, p, t0, log) in list(running.items()):
            if p.poll() is None:
                continue
            log.close()
            hours = (time.time() - t0) / 3600
            if p.returncode == 0 and is_finished(j, args.runs_root, args.sha):
                st.done.append(j.run_id(args.sha))
                st.durations_h.setdefault(j.arch, []).append(hours)
                print(f"[queue] done  {j.run_id(args.sha)} ({hours:.2f} h)", flush=True)
            else:
                st.failed.append(j.run_id(args.sha))
                _move_failed(j, args.runs_root, args.sha)
                print(f"[queue] FAILED {j.run_id(args.sha)} (exit {p.returncode})", flush=True)
            del running[gpu]
            free.append(gpu)
            save()
    save()
    print(f"[queue] finished: {len(st.done)} done, {len(st.failed)} failed, {len(st.not_started)} not started")


if __name__ == "__main__":
    main()
