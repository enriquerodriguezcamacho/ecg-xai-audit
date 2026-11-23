"""Check finished runs in results/runs/ (files of SPEC §5) and print their val_a metrics.

--run <run_id> | --pattern <substring> | --expect R1:0-2,R2:0 (grid id -> config name in GRID_NAMES).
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


def check(run_dir: Path) -> bool:
    missing = [n for n in REQUIRED if not (run_dir / n).is_file()]
    if missing:
        print(f"FAIL {run_dir.name}: missing {missing}")
        return False
    m = json.loads((run_dir / "metrics_val.json").read_text())
    r = json.loads((run_dir / "run.json").read_text())
    extra = (
        f" train(shuffled) {m['train_macro_auroc_shuffled_labels']:.4f}"
        if "train_macro_auroc_shuffled_labels" in m
        else ""
    )
    print(
        f"OK   {run_dir.name}: val_a macro AUROC {m['macro_auroc']:.4f} CI [{m['macro_auroc_ci95'][0]:.4f}, "
        f"{m['macro_auroc_ci95'][1]:.4f}] (n {m['n']}), windowed {m['windowed_macro_auroc']:.4f}, "
        f"epoch {m['checkpoint_epoch']}/{m['epochs_run']}, {r['seconds_per_epoch_mean']:.0f} s/epoch{extra}"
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
    args = ap.parse_args()
    ok = True
    if args.run:
        ok = check(RUNS / args.run)
    elif args.pattern:
        dirs = sorted(d for d in RUNS.glob(f"*{args.pattern}*") if d.is_dir())
        if not dirs:
            print(f"FAIL no run matches {args.pattern!r}")
        ok = bool(dirs) and all([check(d) for d in dirs])
    else:
        for item in args.expect.split(","):
            gid, seeds = item.split(":")
            for s in _seeds(seeds):
                dirs = sorted(RUNS.glob(f"{GRID_NAMES[gid]}_s{s}_*"))
                if not dirs:
                    print(f"FAIL {gid} seed {s}: no run {GRID_NAMES[gid]}_s{s}_*")
                    ok = False
                else:
                    ok = check(dirs[-1]) and ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
