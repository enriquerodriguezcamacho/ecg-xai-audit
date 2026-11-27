"""EXPLORATORY, not pre-registered (D-047): recall of the conformal prediction sets by sex on fold 10, R1 seed 0.

uv run python scripts/posthoc_conformal_by_sex.py

The prediction sets are rebuilt exactly as in the frozen evaluation: temperature fitted on val_a and conformal risk
control calibrated on the conformal half of fold 9 (``ecgxai.interventions.calibration_conformal.run``, the only
reader of that half), applied to the stored fold-10 logits of the frozen model (results/final/preds). Nothing is
refitted on fold 10. Reports the mean per-record recall (records with at least one label) and the mean set size for
women and men, each with a patient-bootstrap 95 % CI (P0 settings), and the female - male difference with a
bootstrap CI and a two-sided bootstrap p-value. Refuses to run unless the unlock flag and results/final exist.
Writes results/posthoc/conformal_by_sex.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta
from ecgxai.eval.bootstrap import _resamples
from ecgxai.interventions.calibration_conformal import run
from ecgxai.xai_eval.criteria import load_prereg

RES = REPO_ROOT / "results"
RUN = "resnet1d_wang_superdiag_s0_597f401"
GROUPS = ("female", "male")


def check_gate(res: Path = RES) -> None:
    if not (res / "FINAL_EVAL_UNLOCKED").is_file() or not (res / "final" / "MANIFEST.json").is_file():
        raise SystemExit("only after the unlock and once results/final exists (D-047)")


def by_sex(
    recall: np.ndarray, size: np.ndarray, sex: np.ndarray, patients: np.ndarray, n: int, seed: int
) -> pd.DataFrame:
    """Recall and set size per sex with patient-bootstrap CIs, plus female - male differences.

    Parameters
    ----------
    recall : (N,) per-record recall, NaN for records without labels (excluded from recall).
    size : (N,) prediction-set size.
    sex : (N,) "female" / "male".
    patients : (N,) patient ids (bootstrap clusters; one resample shared by both groups).
    n, seed : bootstrap resamples and seed.

    Returns
    -------
    DataFrame with columns group, metric, value, ci_low, ci_high, p, n_records, n_patients.
    """
    has_label = ~np.isnan(recall)
    values = {"recall": recall, "set_size": size}
    masks = {"recall": has_label, "set_size": np.ones(len(sex), bool)}
    boot = {(g, m): [] for g in GROUPS for m in values}
    for idx in _resamples(np.asarray(patients), np.ones((len(sex), 1)), n, seed):
        for g in GROUPS:
            for m, arr in values.items():
                sel = idx[(sex[idx] == g) & masks[m][idx]]
                boot[(g, m)].append(arr[sel].mean())
    rows, point = [], {}
    for g in GROUPS:
        for m, arr in values.items():
            sel = (sex == g) & masks[m]
            point[(g, m)] = float(arr[sel].mean())
            b = np.asarray(boot[(g, m)])
            rows.append(
                {
                    "group": g,
                    "metric": m,
                    "value": point[(g, m)],
                    "ci_low": float(np.quantile(b, 0.025)),
                    "ci_high": float(np.quantile(b, 0.975)),
                    "p": np.nan,
                    "n_records": int(sel.sum()),
                    "n_patients": int(len(set(patients[sel]))),
                }
            )
    for m in values:
        d = np.asarray(boot[("female", m)]) - np.asarray(boot[("male", m)])
        p = 1.0 if np.all(d == 0) else float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        sel = np.isin(sex, GROUPS) & masks[m]
        rows.append(
            {
                "group": "female - male",
                "metric": m,
                "value": point[("female", m)] - point[("male", m)],
                "ci_low": float(np.quantile(d, 0.025)),
                "ci_high": float(np.quantile(d, 0.975)),
                "p": p,
                "n_records": int(sel.sum()),
                "n_patients": int(len(set(patients[sel]))),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    check_gate()
    z = np.load(RES / "final" / "preds" / f"{RUN}.npz")
    prereg = load_prereg()
    target = float(pd.read_csv(RES / "final" / "conformal.csv")["target_recall"].iloc[0])
    meta = load_meta()
    _, _, res = run(RES / "runs" / RUN, meta, target, logits_eval=z["logits"], y_eval=z["y"].astype(int))
    ids = z["ids"]
    p0 = prereg["P0"]
    out = by_sex(
        res["recall"],
        res["set_size"].astype(float),
        meta.loc[ids, "sex_label"].to_numpy(),
        meta.loc[ids, "patient_id"].to_numpy(),
        p0["bootstrap_n"],
        p0["bootstrap_seed"],
    )
    out.insert(0, "model", RUN)
    out.insert(1, "target_recall", target)
    out["overall_recall"] = float(np.nanmean(res["recall"]))
    out["overall_set_size"] = float(res["set_size"].mean())
    (RES / "posthoc").mkdir(exist_ok=True)
    out.to_csv(RES / "posthoc" / "conformal_by_sex.csv", index=False)
    print(out.round(4).to_string(index=False))
    print("[posthoc_conformal_by_sex] -> results/posthoc/conformal_by_sex.csv (exploratory, D-047)")


if __name__ == "__main__":
    main()
