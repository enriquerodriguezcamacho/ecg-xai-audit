"""Check finished runs in results/runs/ (files of SPEC §5) and print their val_a metrics.

--run <run_id> | --pattern <substring> | --expect R1:0-2,R2:0 (grid id -> config name in GRID_NAMES).
--root <dir> checks another runs directory (e.g. results/kaggle_inbox/<session>/.../runs, D-020); --expect-sha <sha>
also requires run.json git_sha == sha and dirty == false; --expect-device cpu|cuda requires that device.
"""

import argparse
import json
import sys
from pathlib import Path

from ecgxai.data import REPO_ROOT

RUNS = REPO_ROOT / "results" / "runs"
REQUIRED = (
    "config.yaml",
    "model.safetensors",
    "normalizer.json",
    "history.csv",
    "metrics_val.json",
    "preds_val_a.npz",
    "preds_val_b.npz",
    "run.json",
)
# grid id -> config name prefix (completed by scripts/make_grid_configs.py in M6)
GRID_NAMES = {
    "R1": "resnet1d_wang_superdiag",
    "R2": "resnet1d_wang_subdiag",
    "R3": "xresnet1d50_superdiag",
    "R4": "resnet1d_wang_superdiag_shuffled",
}


def check(run_dir: Path, expect_sha: str | None = None, expect_device: str | None = None) -> bool:
    missing = [n for n in REQUIRED if not (run_dir / n).is_file()]
    if missing:
        print(f"FAIL {run_dir.name}: missing {missing}")
        return False
    m = json.loads((run_dir / "metrics_val.json").read_text())
    r = json.loads((run_dir / "run.json").read_text())
    if expect_sha is not None and (r["git_sha"] != expect_sha or r["dirty"] or not run_dir.name.endswith(expect_sha)):
        print(f"FAIL {run_dir.name}: git_sha {r['git_sha']} dirty {r['dirty']} (expected {expect_sha}, clean)")
        return False
    if expect_device is not None and r.get("device", "cpu") != expect_device:
        print(f"FAIL {run_dir.name}: device {r.get('device', 'cpu')} (expected {expect_device})")
        return False
    try:
        from safetensors import safe_open

        with safe_open(str(run_dir / "model.safetensors"), framework="pt") as f:
            if not list(f.keys()):
                raise ValueError("no tensors")
    except Exception as e:  # noqa: BLE001 - any unreadable checkpoint is a failed run
        print(f"FAIL {run_dir.name}: model.safetensors unreadable ({e})")
        return False
    extra = (
        f" train(shuffled) {m['train_macro_auroc_shuffled_labels']:.4f}"
        if "train_macro_auroc_shuffled_labels" in m
        else ""
    )
    print(
        f"OK   {run_dir.name}: val_a macro AUROC {m['macro_auroc']:.4f} CI [{m['macro_auroc_ci95'][0]:.4f}, "
        f"{m['macro_auroc_ci95'][1]:.4f}] (n {m['n']}), windowed {m['windowed_macro_auroc']:.4f}, "
        f"epoch {m['checkpoint_epoch']}/{m['epochs_run']}, {r['seconds_per_epoch_mean']:.0f} s/epoch, "
        f"{r.get('device', 'cpu')}{extra}"
    )
    return True


def _seeds(spec: str) -> list[int]:
    if "-" in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(spec)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--pattern")
    g.add_argument("--expect")
    ap.add_argument("--root", type=Path, default=RUNS, help="runs directory (default results/runs)")
    ap.add_argument("--expect-sha")
    ap.add_argument("--expect-device", choices=("cpu", "cuda"))
    args = ap.parse_args()
    RUNS_ = args.root
    kw = {"expect_sha": args.expect_sha, "expect_device": args.expect_device}
    ok = True
    if args.run:
        ok = check(RUNS_ / args.run, **kw)
    elif args.pattern:
        dirs = sorted(d for d in RUNS_.glob(f"*{args.pattern}*") if d.is_dir())
        if not dirs:
            print(f"FAIL no run matches {args.pattern!r}")
        ok = bool(dirs) and all([check(d, **kw) for d in dirs])
    else:
        for item in args.expect.split(","):
            gid, seeds = item.split(":")
            for s in _seeds(seeds):
                pat = f"{GRID_NAMES[gid]}_s{s}_{args.expect_sha}" if args.expect_sha else f"{GRID_NAMES[gid]}_s{s}_*"
                dirs = sorted(d for d in RUNS_.glob(pat) if d.is_dir())
                if len(dirs) > 1:
                    print(f"FAIL {gid} seed {s}: {len(dirs)} runs ({[d.name for d in dirs]}); pass --expect-sha")
                    ok = False
                    continue
                if not dirs:
                    print(f"FAIL {gid} seed {s}: no run {GRID_NAMES[gid]}_s{s}_*")
                    ok = False
                else:
                    ok = check(dirs[-1], **kw) and ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
