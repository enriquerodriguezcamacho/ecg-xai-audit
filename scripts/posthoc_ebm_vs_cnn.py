"""EXPLORATORY, not pre-registered (D-046): paired fold-10 comparison of macro AUROC, EBM on Uni-G features minus the
CNN (the mean over R1 seeds 0-4, and R1 seed 0), with a patient-bootstrap 95 % CI and a two-sided bootstrap p-value.

uv run python scripts/posthoc_ebm_vs_cnn.py

Reads only results/final/preds (the stored fold-10 scores of the frozen models; the EBM scores come from the same
frozen evaluation) and refuses to run unless the unlock flag and results/final exist. Writes
results/posthoc/ebm_vs_cnn.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta
from ecgxai.interventions.dev_tables import diff_vs_reference
from ecgxai.xai_eval.criteria import load_prereg

RES = REPO_ROOT / "results"
R1 = [f"resnet1d_wang_superdiag_s{s}_597f401" for s in range(5)]


def check_gate(res: Path = RES) -> None:
    if not (res / "FINAL_EVAL_UNLOCKED").is_file() or not (res / "final" / "MANIFEST.json").is_file():
        raise SystemExit("only after the unlock and once results/final exists (D-046)")


def compare(y: np.ndarray, p_ebm: np.ndarray, p_cnn: list[np.ndarray], patients: np.ndarray, n: int, seed: int):
    """Rows for EBM - mean(CNN seeds) and EBM - first seed (paired over the same patient resamples)."""
    rows = []
    for label, refs in (("EBM - mean of R1 seeds 0-4", p_cnn), ("EBM - R1 seed 0", p_cnn[:1])):
        d = diff_vs_reference(y, p_ebm, refs, patients, n, seed)
        rows.append({"comparison": label, "n_records": int(len(y)), "n_patients": int(len(set(patients))), **d})
    return pd.DataFrame(rows)


def main() -> None:
    check_gate()
    preds = RES / "final" / "preds"
    zs = [np.load(preds / f"{r}.npz") for r in R1]
    g = np.load(preds / "glassbox_ebm_features.npz")
    ids, y = zs[0]["ids"], zs[0]["y"].astype(int)
    for z in zs:
        if not np.array_equal(z["ids"], ids) or [str(c) for c in z["classes"]] != ["NORM", "MI", "STTC", "CD", "HYP"]:
            raise SystemExit("prediction files are not aligned")
    if not np.array_equal(g["ids"], ids):
        raise SystemExit("EBM scores are not aligned with the CNN predictions")
    p_cnn = [1 / (1 + np.exp(-z["logits"])) for z in zs]
    p0 = load_prereg()["P0"]
    out = compare(
        y, g["p"], p_cnn, load_meta().loc[ids, "patient_id"].to_numpy(), p0["bootstrap_n"], p0["bootstrap_seed"]
    )
    (RES / "posthoc").mkdir(exist_ok=True)
    out.to_csv(RES / "posthoc" / "ebm_vs_cnn.csv", index=False)
    print(out.round(4).to_string(index=False))
    print("[posthoc_ebm_vs_cnn] -> results/posthoc/ebm_vs_cnn.csv (exploratory, D-046)")


if __name__ == "__main__":
    main()
