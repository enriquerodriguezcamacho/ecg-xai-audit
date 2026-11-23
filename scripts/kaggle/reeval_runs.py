"""Cross-environment check of imported GPU runs (D-028): load each checkpoint with the local torch on CPU and
re-evaluate val_a; the macro AUROC must match the value stored by the Kaggle run within --tol.

uv run python scripts/kaggle/reeval_runs.py --runs <run_id>,<run_id> [--tol 0.002]

Writes results/kaggle/reeval.csv (appends one row per run): stored vs local macro AUROC, abs difference, max abs
logit difference, torch versions. Exit 1 if any run is outside the tolerance or fails to load.
"""

import argparse
import json
import sys

import numpy as np
import pandas as pd
import torch
import yaml

from ecgxai.config import validate_dict
from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta
from ecgxai.data.dataset import ECGDataset
from ecgxai.data.normalization import Normalizer
from ecgxai.data.splits import make_splits
from ecgxai.eval.metrics import macro_auroc
from ecgxai.models.io import load_run
from ecgxai.train.loop import _record_transforms, predict, targets

RUNS = REPO_ROOT / "results" / "runs"
OUT = REPO_ROOT / "results" / "kaggle" / "reeval.csv"


def reeval(run_id: str) -> dict:
    """Stored vs locally recomputed val_a numbers for one run (full 10 s records, no augmentation)."""
    d = RUNS / run_id
    stored = json.loads((d / "metrics_val.json").read_text())
    run = json.loads((d / "run.json").read_text())
    z = np.load(d / "preds_val_a.npz")
    model, classes = load_run(run_id)  # CPU, local torch
    if list(classes) != list(z["classes"]):
        raise RuntimeError(f"{run_id}: class order differs between metrics and stored predictions")
    # rebuild the val_a record transforms exactly as training did (band-pass, segment removal, artefact on val_a)
    cfg = validate_dict(yaml.safe_load((d / "config.yaml").read_text()))
    meta = load_meta()
    splits = make_splits(meta)
    ids_by_split = {k: splits[k] for k in ("train", "val_a")}  # same order as train(): val_a gets seed + 1
    y_all, _ = targets(cfg, meta)
    tfs = _record_transforms(cfg, meta, ids_by_split, y_all, Normalizer.load(d / "normalizer.json"), int(run["seed"]))
    if not np.array_equal(z["ids"], splits["val_a"]):
        raise RuntimeError(f"{run_id}: stored val_a ids differ from make_splits (limit_eval run?)")
    ds = ECGDataset(z["ids"], z["y"].astype(np.float32), None, augment=None, record_transform=tfs["val_a"])
    logits = predict(model, ds, device="cpu")
    local = macro_auroc(z["y"], 1 / (1 + np.exp(-logits)))
    return {
        "run_id": run_id,
        "device": run.get("device", "cpu"),
        "torch_train": run.get("torch"),
        "torch_local": torch.__version__,
        "stored_macro_auroc": stored["macro_auroc"],
        "local_macro_auroc": local,
        "abs_diff": abs(local - stored["macro_auroc"]),
        "max_abs_logit_diff": float(np.abs(logits - z["logits"]).max()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, type=lambda s: [x for x in s.split(",") if x])
    ap.add_argument("--tol", type=float, default=0.002, help="max abs macro AUROC difference")
    a = ap.parse_args()
    rows, ok = [], True
    for r in a.runs:
        try:
            row = reeval(r)
        except Exception as e:  # noqa: BLE001 - a run that cannot be loaded or evaluated fails the check
            print(f"FAIL {r}: {e}")
            ok = False
            continue
        row["ok"] = row["abs_diff"] <= a.tol
        ok = ok and row["ok"]
        rows.append(row)
        print(
            f"{'OK  ' if row['ok'] else 'FAIL'} {r}: stored {row['stored_macro_auroc']:.4f} local "
            f"{row['local_macro_auroc']:.4f} (|diff| {row['abs_diff']:.5f}, max |logit diff| "
            f"{row['max_abs_logit_diff']:.4f}; torch {row['torch_train']} -> {row['torch_local']})"
        )
    if rows:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
