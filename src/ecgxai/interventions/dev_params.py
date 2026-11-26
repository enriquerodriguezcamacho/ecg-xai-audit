"""Parameters fixed in development that the frozen evaluation recomputes from the stored fold-9 predictions: per-class
F1 thresholds (val_a) of every frozen run, per-class temperature and the conformal (CRC) controller of the main run,
and the per-class ThresholdOptimizer of R1 s0-s2 (fitted on val_a, applied with ``TO_RANDOM_STATE``). They are recorded
on the laptop (docs/m14_expected_dev_params.json) and compared on the DGX before anything else runs (m14_chain.sh):
discrete values (counts, labels, operators, decision fingerprints) must be equal, continuous ones within ``TOL``.
No fold-10 record enters any of these values.
"""

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ecgxai.eval.metrics import choose_thresholds
from ecgxai.interventions.calibration_conformal import run as conformal_run
from ecgxai.interventions.fairness import apply_threshold_optimizers, fit_threshold_optimizers

TOL = 1e-6
TO_RANDOM_STATE = 0  # random_state of ThresholdOptimizer.predict everywhere (development, frozen evaluation)
MAIN = "resnet1d_wang_superdiag_s0_597f401"
TO_RUNS = [f"resnet1d_wang_superdiag_s{s}_597f401" for s in range(3)]


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(np.asarray(a, bool)).tobytes() + str(np.shape(a)).encode()).hexdigest()


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _op(op) -> dict:
    thr = float(getattr(op, "threshold", getattr(op, "_threshold", np.nan)))
    return {"operator": str(getattr(op, "operator", getattr(op, "_operator", "?"))), "threshold": thr}


def compute(runs_root: Path, meta: pd.DataFrame, runs: list[str], target_recall: float) -> dict:
    """All development parameters the frozen evaluation recomputes (see module docstring)."""
    out: dict = {"tolerance_continuous": TOL, "threshold_optimizer_random_state": TO_RANDOM_STATE, "thresholds": {}}
    for r in runs:
        z = np.load(runs_root / r / "preds_val_a.npz")
        out["thresholds"][r] = choose_thresholds(z["y"].astype(int), _sigmoid(z["logits"]), ids=z["ids"]).tolist()
    _, _, res = conformal_run(runs_root / MAIN, meta, target_recall)
    out["temperature"] = {MAIN: np.asarray(res["temperature"], float).tolist()}
    out["conformal"] = {
        MAIN: {
            "n_calibration": int(res["n_calibration"]),
            "val_a_sets_sha256": _sha(res["sets_a"]),
            "val_a_mean_set_size": float(np.mean(res["set_size"])),
        }
    }
    out["threshold_optimizer"] = {}
    for r in TO_RUNS:
        z = np.load(runs_root / r / "preds_val_a.npz")
        y, p, ids = z["y"].astype(int), _sigmoid(z["logits"]), z["ids"]
        sex = meta.loc[ids, "sex_label"].to_numpy()
        tos = fit_threshold_optimizers(y, p, sex, ids=ids)
        per_class = []
        for to in tos:
            d = to.interpolated_thresholder_.interpolation_dict
            per_class.append(
                {
                    g: {
                        "p0": float(v["p0"]),
                        "p1": float(v["p1"]),
                        "op0": _op(v["operation0"]),
                        "op1": _op(v["operation1"]),
                    }
                    for g, v in sorted(d.items())
                }
            )
        dec = apply_threshold_optimizers(tos, p, sex, seed=TO_RANDOM_STATE)
        out["threshold_optimizer"][r] = {"per_class": per_class, "val_a_decisions_sha256": _sha(dec)}
    return out


def compare(expected, got, tol: float = TOL, path: str = "") -> list[str]:
    """Mismatches between two parameter trees: floats within ``tol`` (inf equal to inf, NaN to NaN), everything else
    (ints, bools, strings, list lengths, keys) exactly equal."""
    bad = []
    if isinstance(expected, dict) and isinstance(got, dict):
        if set(expected) != set(got):
            return [f"{path}: keys differ ({sorted(set(expected) ^ set(got))})"]
        for k in expected:
            bad += compare(expected[k], got[k], tol, f"{path}/{k}")
    elif isinstance(expected, list) and isinstance(got, list):
        if len(expected) != len(got):
            return [f"{path}: length {len(expected)} != {len(got)}"]
        for i, (a, b) in enumerate(zip(expected, got, strict=True)):
            bad += compare(a, b, tol, f"{path}[{i}]")
    elif isinstance(expected, float) or isinstance(got, float):
        a, b = float(expected), float(got)
        same = (
            (math.isnan(a) and math.isnan(b)) or a == b or (math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol)
        )
        if not same:
            bad.append(f"{path}: {a!r} != {b!r} (tolerance {tol})")
    elif expected != got:
        bad.append(f"{path}: {expected!r} != {got!r}")
    return bad


__all__ = ["compute", "compare", "TOL", "TO_RANDOM_STATE"]
