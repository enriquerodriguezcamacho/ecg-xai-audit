"""Glass-box baselines on val_a (SPEC §7, M6): prevalence, LR (age + sex), elastic-net LR on Uni-G features + age + sex
(C chosen per class on val_a), EBM; all fitted on the train ids. Adds the CNN (results/main_run.txt) when available.

Outputs results/glassbox/: val_a_metrics.csv (model, macro AUROC, 95 % CI, per-class AUROC), chosen.json,
models/<name>.joblib, preds_val_a.npz.
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta
from ecgxai.data.labels import SUPERCLASSES
from ecgxai.data.splits import make_splits
from ecgxai.eval.bootstrap import bootstrap_ci
from ecgxai.eval.metrics import macro_auroc, per_class_auroc
from ecgxai.glassbox.features import load_features
from ecgxai.glassbox.models import fit_ebm, fit_lr_agesex, fit_lr_features, fit_prevalence

OUT = REPO_ROOT / "results" / "glassbox"
BOOTSTRAP_N = 1000


def _row(name: str, y: np.ndarray, p: np.ndarray, patients: np.ndarray) -> dict:
    point, lo, hi = bootstrap_ci(macro_auroc, y, p, patients, n=BOOTSTRAP_N, seed=0)
    per = per_class_auroc(y, p)
    return {
        "model": name,
        "split": "val_a",
        "n": len(y),
        "macro_auroc": point,
        "ci_low": lo,
        "ci_high": hi,
        "ci_method": f"patient bootstrap {BOOTSTRAP_N}, seed 0",
        **{f"auroc_{c}": v for c, v in zip(SUPERCLASSES, per, strict=True)},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-jobs", type=int, required=True, help="CPU cores for EBM (leave cores for the training queue)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--skip-ebm", action="store_true", help="only the fast baselines (for a partial table)")
    args = ap.parse_args()
    meta = load_meta()
    s = make_splits(meta)
    tr, va = s["train"], s["val_a"]
    cols = [f"y_{c}" for c in SUPERCLASSES]
    y_tr, y_va = meta.loc[tr, cols].to_numpy(int), meta.loc[va, cols].to_numpy(int)
    X_tr, X_va = load_features(meta, tr), load_features(meta, va)
    patients = meta.loc[va, "patient_id"].to_numpy()
    (OUT / "models").mkdir(parents=True, exist_ok=True)

    models = [fit_prevalence(y_tr, tr), fit_lr_agesex(X_tr, y_tr, tr)]
    print("[glassbox] fitting LR features (C on val_a)", flush=True)
    models.append(fit_lr_features(X_tr, y_tr, tr, X_va, y_va))
    if not args.skip_ebm:
        print("[glassbox] fitting EBM", flush=True)
        models.append(fit_ebm(X_tr, y_tr, tr, seed=args.seed, n_jobs=args.n_jobs))
    rows, preds = [], {}
    for m in models:
        p = m.predict(X_va)
        preds[m.name] = p
        rows.append(_row(m.name, y_va, p, patients))
        joblib.dump(m, OUT / "models" / f"{m.name}.joblib")
        print(f"[glassbox] {m.name}: val_a macro AUROC {rows[-1]['macro_auroc']:.4f}", flush=True)
    main_run = REPO_ROOT / "results" / "main_run.txt"
    if main_run.is_file():
        run_id = main_run.read_text().strip()
        z = np.load(REPO_ROOT / "results" / "runs" / run_id / "preds_val_a.npz")
        if not np.array_equal(z["ids"], va):
            raise RuntimeError("CNN val_a predictions are not aligned with make_splits val_a")
        p = 1 / (1 + np.exp(-z["logits"]))
        preds["cnn_" + run_id] = p
        rows.append(_row(f"cnn ({run_id})", y_va, p, patients))
    else:
        print("[glassbox] results/main_run.txt missing: CNN row added after R1 s0 finishes")
    pd.DataFrame(rows).to_csv(OUT / "val_a_metrics.csv", index=False)
    (OUT / "chosen.json").write_text(
        json.dumps({m.name: {"fitted_on": m.fitted_on, "chosen": m.chosen} for m in models}, indent=1, default=str)
        + "\n"
    )
    np.savez(OUT / "preds_val_a.npz", ids=va, y=y_va, **{k.replace(" ", "_"): v for k, v in preds.items()})
    print(pd.DataFrame(rows)[["model", "macro_auroc", "ci_low", "ci_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
