"""One-command import of the DGX results (D-035): integrity, store swap, CPU-vs-GPU comparison, figures and tables.

uv run python scripts/import_dgx.py <results_dgx.tar.gz> [<results_dgx_extra.tar.gz> <results_q1.tar.gz> ...]

1. every tar: gzip / member check (no absolute or .. paths), extracted to a fresh results/dgx_inbox/<stamp>/;
2. results/dgx_env.json and every battery verdicts.json must say device cuda; every git sha recorded in the imported
   outputs is checked against the DGX code sha (--code-sha, default 09a2650): a different sha is accepted only if
   `git diff --stat <code-sha> <sha> -- src scripts configs` is empty (e.g. the DGX_STATUS commits that landed on master
   during run_all: stage c / d carry a0f1bdd) or, for queue-stage outputs, if it is the feature-branch code of
   docs/dev/DGX_QUEUE.md; the result goes to results/repro/import_report.json;
3. the laptop CPU store results/xai -> results/xai_cpu (once); the GPU store -> results/xai (new run/method dirs only);
   results/xai_eval, xai_eval_r4b, xai_eval_seeds, global, reliance copied without overwriting anything;
4. R4b (if present) imported with scripts/kaggle/import_runs.py and re-evaluated on CPU (reeval_runs.py);
5. CPU side of the D-035 metric comparison: store-only checks on results/xai_cpu -> results/xai_eval_cpu; then the
   attribution and metric comparison -> results/repro/cpu_vs_gpu.json (+ .csv);
6. configs/ from the bundles (Q4 R5 XAI-subset configs and queue) merged into the repo's configs/ the same way
   (new files copied, existing ones must be byte-identical, else stop); commit them afterwards;
7. official figures F2-F7 (make_dev_figures.py --official), T1 / T2 (make_tables.py) and the dev intervention tables.
Stops at the first failed step; nothing already in results/ is overwritten (a clash stops the import).
"""

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ecgxai.data import REPO_ROOT
from ecgxai.xai.store import AttributionStore
from ecgxai.xai_eval.repro import attribution_diff, classify_shas, flag_diff, git_code_diff, metric_diff

RES = REPO_ROOT / "results"
PY = sys.executable
R1, R1S1 = "resnet1d_wang_superdiag_s0_597f401", "resnet1d_wang_superdiag_s1_597f401"
R2, R3 = "resnet1d_wang_subdiag_s0_597f401", "xresnet1d50_superdiag_s0_597f401"
DGX_CODE_SHA = "09a2650"  # master with every DGX fix (TF32 off, deterministic flags; D-037)
QUEUE_PREFIXES = (  # outputs of docs/dev/DGX_QUEUE.md stages run from the feature-branch worktree
    "xai_eval_seeds/",
    "global/",
    "reliance/",
    "runs/resnet1d_wang_superdiag_leads_xai_",
)


def log(msg: str) -> None:
    print(f"[import_dgx] {msg}", flush=True)


def run(cmd: list[str]) -> None:
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)


def safe_extract(tar_path: Path, dest: Path) -> None:
    with tarfile.open(tar_path) as t:
        for m in t.getmembers():
            if m.name.startswith("/") or ".." in Path(m.name).parts:
                raise SystemExit(f"{tar_path}: unsafe member {m.name}")
        t.extractall(dest, filter="data")


def merge_tree(src: Path, dst: Path) -> list[str]:
    """Copy src into dst; files that already exist must be byte-identical (else stop). Returns new relative paths."""
    new = []
    for f in sorted(p for p in src.rglob("*") if p.is_file()):
        rel = f.relative_to(src)
        target = dst / rel
        if target.exists():
            if target.read_bytes() != f.read_bytes():
                raise SystemExit(f"clash: {target} exists with different content (not overwritten)")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
        new.append(str(rel))
    return new


def store_device(root: Path) -> set[str]:
    devs = set()
    for f in root.rglob("*.npz"):
        if f.name.startswith("_"):
            continue
        with np.load(f) as z:
            rt = json.loads(str(z["meta"])).get("params", {}).get("runtime", {})
        devs.add(rt.get("device", "cpu (no runtime record)"))
    return devs


def recorded_shas(results_dir: Path, diagnostics: bool = False) -> dict[str, list[str]]:
    """{git sha: [paths relative to results/]} from the runtime records of an extracted bundle (store .npz meta,
    run.json, verdicts.json, status.json, summary*.json). Top-level directories starting with "_" (smoke tests) are
    diagnostics that are never imported: they are returned only with ``diagnostics=True`` (and only them)."""
    out: dict[str, list[str]] = {}

    def add(sha, f):
        rel = f.relative_to(results_dir)
        if sha and rel.parts[0].startswith("_") == diagnostics:
            out.setdefault(str(sha), []).append(str(rel))

    for f in results_dir.rglob("*.npz"):
        if not f.name.startswith("_"):
            with np.load(f) as z:
                if "meta" in z.files:  # AttributionStore entries; other arrays (profiles, checkpoints) carry no meta
                    add(json.loads(str(z["meta"])).get("params", {}).get("runtime", {}).get("git_sha"), f)
    for f in results_dir.rglob("*.json"):
        if f.name in ("run.json", "verdicts.json", "status.json") or f.name.startswith("summary"):
            try:
                d = json.loads(f.read_text())
            except ValueError:
                continue
            if isinstance(d, dict):
                add(d.get("git_sha") or (d.get("runtime") or {}).get("git_sha"), f)
    return out


def compare(inbox_root: Path) -> dict:
    cpu, gpu = AttributionStore(RES / "xai_cpu"), AttributionStore(RES / "xai")
    attr = []
    for run_dir in sorted((RES / "xai_cpu").iterdir()):
        if not run_dir.is_dir():
            continue
        for mdir in sorted(run_dir.iterdir()):
            for f in mdir.glob("*.npz"):
                if gpu.path(run_dir.name, mdir.name, f.stem).is_file():
                    d = attribution_diff(
                        cpu.get(run_dir.name, mdir.name, f.stem), gpu.get(run_dir.name, mdir.name, f.stem), mdir.name
                    )
                    attr.append({"run": run_dir.name, "split": f.stem, **d})
    out = {"attributions": attr}
    gdir, cdir = RES / "xai_eval" / R1 / "probe_val", RES / "xai_eval_cpu" / R1 / "probe_val"
    if (gdir / "summary.csv").is_file() and (cdir / "summary.csv").is_file():
        m = metric_diff(pd.read_csv(cdir / "summary.csv"), pd.read_csv(gdir / "summary.csv"))
        m.to_csv(RES / "repro" / "cpu_vs_gpu_metrics.csv", index=False)
        vc = json.loads((cdir / "verdicts.json").read_text())["verdicts"]
        vg = json.loads((gdir / "verdicts.json").read_text())["verdicts"]
        out["metrics"] = {
            "n_compared": int(len(m)),
            "n_outside_tolerance": int((~m["within_tolerance"]).sum()),
            "flag_differences": flag_diff(vc, vg),
        }
    out["attributions_outside_tolerance"] = [f"{a['run']} {a['method']}" for a in attr if not a["reproducible"]]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tars", nargs="+", type=Path)
    ap.add_argument("--skip-figures", action="store_true")
    ap.add_argument(
        "--results", type=Path, default=None, help="results root to import into (default results/; dry runs use a copy)"
    )
    ap.add_argument("--code-sha", default=DGX_CODE_SHA, help="code sha the DGX outputs must match (D-037)")
    a = ap.parse_args()
    global RES
    if a.results is not None:
        RES = a.results.resolve()
    inbox = RES / "dgx_inbox" / time.strftime("%Y%m%d_%H%M%S")
    inbox.mkdir(parents=True)
    for t in a.tars:
        log(f"checking {t}")
        safe_extract(t, inbox)
    env = (
        json.loads((inbox / "results" / "dgx_env.json").read_text())
        if (inbox / "results" / "dgx_env.json").is_file()
        else {}
    )
    if env and env.get("device") != "cuda":
        raise SystemExit(f"dgx_env.json device {env.get('device')} != cuda")
    log(f"DGX runtime: {env}")
    (RES / "repro").mkdir(exist_ok=True)
    prov = classify_shas(
        recorded_shas(inbox / "results"),
        a.code_sha,
        lambda ref, sha: git_code_diff(ref, sha, REPO_ROOT),
        QUEUE_PREFIXES,
    )
    report = {
        "inbox": str(inbox),
        "tars": [str(t) for t in a.tars],
        "dgx_env": env,
        "provenance": prov,
        "diagnostics_not_imported": {k: len(v) for k, v in recorded_shas(inbox / "results", diagnostics=True).items()},
    }
    (RES / "repro" / "import_report.json").write_text(json.dumps(report, indent=1) + "\n")
    for r in prov["shas"]:
        log(f"sha {r['sha']}: {r['status']} ({r['n_outputs']} outputs){' ' + r['diff'] if r['diff'] else ''}")
    if not prov["ok"]:
        raise SystemExit("provenance check failed (results/repro/import_report.json); nothing merged")
    gpu_store = inbox / "results" / "xai"
    if gpu_store.is_dir():
        devs = store_device(gpu_store)
        if devs != {"cuda"}:
            raise SystemExit(f"GPU store holds maps from devices {devs}")
        if not (RES / "xai_cpu").exists():
            log("renaming the laptop CPU store results/xai -> results/xai_cpu (reproducibility reference, D-035)")
            (RES / "xai").rename(RES / "xai_cpu")
            (RES / "xai").mkdir()
            shutil.copy2(RES / "xai_cpu" / "_train_stats.npz", RES / "xai" / "_train_stats.npz")
        log(f"GPU store: {len(merge_tree(gpu_store, RES / 'xai'))} new files")
    for sub in ("xai_eval", "xai_eval_r4b", "xai_eval_seeds", "global", "reliance", "dgx_stages"):
        if (inbox / "results" / sub).is_dir():
            log(f"{sub}: {len(merge_tree(inbox / 'results' / sub, RES / sub))} new files")
    if (inbox / "configs").is_dir():  # Q4: R5 XAI-subset configs and queue files written on the DGX
        new_cfg = merge_tree(inbox / "configs", REPO_ROOT / "configs")
        report["configs_imported"] = new_cfg
        log(f"configs: {len(new_cfg)} new files (byte-identical existing files kept): {new_cfg}")
    for sub in ("xai_eval", "xai_eval_r4b", "xai_eval_seeds"):
        for v in (RES / sub).rglob("verdicts.json") if (RES / sub).is_dir() else []:
            if "_ckpt" not in v.parts and json.loads(v.read_text()).get("runtime", {}).get("device") != "cuda":
                raise SystemExit(f"{v}: battery not computed on cuda")
    # DGX-trained runs (R4b at 09a2650, R5 XAI subsets at the queue-branch sha): one import_runs call per code sha
    # (it checks sha / device / checkpoint and moves each run into results/runs), then a CPU re-evaluation
    by_sha: dict[str, list[Path]] = {}
    for d in sorted((inbox / "results" / "runs").glob("*")) if (inbox / "results" / "runs").is_dir() else []:
        by_sha.setdefault(json.loads((d / "run.json").read_text())["git_sha"], []).append(d)
    for sha, dirs in by_sha.items():
        staging = inbox / "runs_by_sha" / sha
        staging.mkdir(parents=True)
        for d in dirs:
            d.rename(staging / d.name)
        run([PY, "scripts/kaggle/import_runs.py", "--inbox", str(staging), "--sha", sha])
        run([PY, "scripts/kaggle/reeval_runs.py", "--runs", ",".join(d.name for d in dirs)])
        report.setdefault("runs_imported", []).extend(d.name for d in dirs)
    if (RES / "xai_cpu").is_dir() and not (RES / "xai_eval_cpu" / R1 / "probe_val" / "summary.csv").is_file():
        run(
            [
                PY,
                "scripts/run_xai_eval.py",
                "--run",
                R1,
                "--split",
                "probe_val",
                "--suite",
                "core",
                "--store-root",
                str(RES / "xai_cpu"),
                "--out",
                str(RES / "xai_eval_cpu"),
                "--no-checkpoint",
                "--only",
                "completeness,agreement,complexity,amplitude,localization,seed,arch",
                "--seed-runs",
                R1S1,
                "--arch-run",
                R3,
                "--sub-run",
                R2,
            ]
        )
    rep = compare(inbox)
    (RES / "repro" / "cpu_vs_gpu.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    report["cpu_vs_gpu"] = {k: v for k, v in rep.items() if k != "attributions"}
    (RES / "repro" / "import_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    log(
        f"CPU vs GPU: {len(rep['attributions'])} store entries compared; outside tolerance: "
        f"{rep['attributions_outside_tolerance']}; metrics: {rep.get('metrics')}"
    )
    if not a.skip_figures:
        run(
            [PY, "scripts/make_dev_figures.py", "--official"]
            + (
                ["--seed-eval", str(next((RES / "xai_eval_seeds").rglob("probe_val")))]
                if (RES / "xai_eval_seeds").is_dir()
                else []
            )
        )
        run([PY, "scripts/make_tables.py", "--table", "T2"])
    log(f"done; inbox kept at {inbox}")


if __name__ == "__main__":
    main()
