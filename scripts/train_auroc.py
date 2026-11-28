"""Overfitting check for the report (M15): macro and per-class AUROC of the R1 runs on their own training records.

uv run python scripts/train_auroc.py [--runs <run_id> ...]

Full 10 s records, single pass, no augmentation (the same evaluation as metrics_val.json), on the train ids of
``make_splits`` (folds 1-8). Reads no fold-9 conformal half and computes nothing on fold 10. Writes
results/overfit/train_auroc.csv with one row per run (train and val_a macro AUROC, best / stopped epoch), and
results/overfit/r1_summary.csv: the mean over the R1 seeds of train, val_a and fold-10 macro AUROC and of the
fold-10 per-class AUROC (the fold-10 numbers are read from results/final/model_metrics.csv, written by the frozen
evaluation). ``--summary-only`` rebuilds the summary from the existing train_auroc.csv.
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch

from ecgxai.config import validate_dict
from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta
from ecgxai.data.dataset import ECGDataset
from ecgxai.data.splits import make_splits
from ecgxai.eval.metrics import macro_auroc, per_class_auroc
from ecgxai.models.io import load_run
from ecgxai.train.loop import predict, rows_of, targets
from ecgxai.utils import seed_everything

RES = REPO_ROOT / "results"
RUNS = RES / "runs"
OUT = REPO_ROOT / "results" / "overfit"
R1 = [f"resnet1d_wang_superdiag_s{s}_597f401" for s in range(5)]


def train_metrics(run_id: str, meta: pd.DataFrame, train_ids: np.ndarray) -> dict:
    """Macro / per-class AUROC on ``train_ids`` for one run, next to its stored val_a numbers."""
    import yaml

    d = RUNS / run_id
    cfg = validate_dict(yaml.safe_load((d / "config.yaml").read_text()))
    y_all, classes = targets(cfg, meta)
    y = y_all[rows_of(meta, train_ids)]
    model, _ = load_run(run_id)
    logits = predict(model, ECGDataset(train_ids, y.astype(np.float32), None, augment=None))
    p = 1 / (1 + np.exp(-logits))
    val = json.loads((d / "metrics_val.json").read_text())
    return {
        "run_id": run_id,
        "n_train": len(train_ids),
        "train_macro_auroc": macro_auroc(y, p),
        "val_a_macro_auroc": val["macro_auroc"],
        **{f"train_auroc_{c}": v for c, v in zip(classes, per_class_auroc(y, p), strict=True)},
        "best_epoch": val["best_epoch"],
        "stopped_epoch": val["stopped_epoch"],
    }


def summary(train: pd.DataFrame) -> pd.DataFrame:
    """One row per split (train, val_a, fold 10) with the mean, min and max over the runs in ``train``."""
    rows = [
        {"split": "train", "metric": "macro_auroc", **_agg(train["train_macro_auroc"])},
        {"split": "val_a", "metric": "macro_auroc", **_agg(train["val_a_macro_auroc"])},
    ]
    final = RES / "final" / "model_metrics.csv"
    if final.is_file():
        m = pd.read_csv(final).set_index("model").reindex(train["run_id"])
        for col in ["macro_auroc", "fmax", *[c for c in m.columns if c.startswith("auroc_")]]:
            if m[col].notna().all():
                rows.append({"split": "fold 10", "metric": col, **_agg(m[col].astype(float))})
    return pd.DataFrame(rows)


def _agg(v: pd.Series) -> dict:
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "n_runs": int(len(v))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=R1)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    if a.summary_only:
        summary(pd.read_csv(OUT / "train_auroc.csv")).to_csv(OUT / "r1_summary.csv", index=False)
        print(f"[train_auroc] -> {(OUT / 'r1_summary.csv').relative_to(REPO_ROOT)}")
        return
    seed_everything(0)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    meta = load_meta()
    train_ids = make_splits(meta)["train"]
    rows = []
    for r in a.runs:
        rows.append(train_metrics(r, meta, train_ids))
        print(f"[train_auroc] {r}: train {rows[-1]['train_macro_auroc']:.4f} val_a {rows[-1]['val_a_macro_auroc']:.4f}")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "train_auroc.csv", index=False)
    summary(pd.DataFrame(rows)).to_csv(OUT / "r1_summary.csv", index=False)
    print(f"[train_auroc] -> {(OUT / 'train_auroc.csv').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
