"""Calibration and conformal risk control (SPEC §11.4; PREREGISTRATION P8.5, P8.6 — verdicts on fold 10 in M14 only).

Development version (M10): per-class temperature fitted on val_a; ECE (15 bins) and Brier before / after on val_a
(in-sample for the temperature, so the "after" numbers are optimistic and labelled as development); MAPIE
``MultiLabelClassificationController(risk="recall", method="crc", target_level)`` calibrated on val_b (the only use
of val_b in the project) and its empirical recall / set sizes reported on val_a. Works on stored logits, no model
forward. Angelopoulos et al. 2022 (conformal risk control); MAPIE 1.6 API verified in M10 (docs/decisions.md).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from mapie.risk_control import MultiLabelClassificationController

from ecgxai.eval.calibration import brier, ece, fit_temperature


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def calibrate_and_control(
    logits_a: np.ndarray,
    y_a: np.ndarray,
    ids_a: np.ndarray,
    logits_b: np.ndarray,
    y_b: np.ndarray,
    target_recall: float,
    allowed_a: np.ndarray | None = None,
    logits_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
) -> dict:
    """Temperature on val_a, CRC calibrated on val_b, evaluated on val_a (development) or on (logits_eval, y_eval)
    (frozen final evaluation: temperature and CRC stay fitted on val_a / val_b).

    Parameters
    ----------
    logits_a, y_a, ids_a : (Na, C), (Na, C), (Na,) val_a logits, labels, ecg_ids (ids checked to be val_a).
    logits_b, y_b : (Nb, C) val_b logits and labels (conformal calibration only).
    target_recall : float
        Target expected recall of the prediction sets (P8.5: 0.9).

    Returns
    -------
    dict with temperature (C,), ece_before / ece_after / brier_before / brier_after (C,), sets_a (Na, C) bool,
    per-sample recall (Na,) (NaN for records without labels), set_size (Na,).
    """
    t = fit_temperature(logits_a, y_a, ids=ids_a, allowed=allowed_a)
    if logits_eval is not None:
        logits_a, y_a = logits_eval, y_eval
    p_before, p_after = _sigmoid(logits_a), _sigmoid(logits_a / t)
    ctrl = MultiLabelClassificationController(
        predict_function=lambda x: _sigmoid(np.asarray(x) / t), risk="recall", method="crc", target_level=target_recall
    )
    has_label = y_b.sum(1) > 0  # recall is undefined without positives; MAPIE requires >= 1 label per row
    ctrl.calibrate(logits_b[has_label], y_b[has_label])
    sets = np.asarray(ctrl.predict(logits_a))
    sets = sets[..., 0] if sets.ndim == 3 else sets
    sets = sets.astype(bool)
    n_pos = y_a.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.where(n_pos > 0, (sets & (y_a == 1)).sum(1) / n_pos, np.nan)
    return {
        "temperature": t,
        "ece_before": ece(y_a, p_before),
        "ece_after": ece(y_a, p_after),
        "brier_before": brier(y_a, p_before),
        "brier_after": brier(y_a, p_after),
        "sets_a": sets,
        "recall": recall,
        "set_size": sets.sum(1),
        "n_calibration": int(has_label.sum()),
        "n_calibration_dropped_no_label": int((~has_label).sum()),
    }


def summary_row(
    model: str,
    res: dict,
    sex: np.ndarray,
    target_recall: float,
    split_label: str = "val_a (dev; temperature in-sample)",
) -> dict:
    """SPEC §11.4 columns (per-class ECE as means, with the P8.6 class count)."""
    better = int((res["ece_after"] < res["ece_before"]).sum())
    return {
        "model": model,
        "split": split_label,
        "ece_before": float(np.mean(res["ece_before"])),
        "ece_after": float(np.mean(res["ece_after"])),
        "classes_ece_improved": better,
        "brier": float(np.mean(res["brier_after"])),
        "target_recall": target_recall,
        "empirical_recall": float(np.nanmean(res["recall"])),
        "mean_set_size": float(res["set_size"].mean()),
        "set_size_F": float(res["set_size"][sex == "female"].mean()),
        "set_size_M": float(res["set_size"][sex == "male"].mean()),
    }


def largest_sets(res: dict, ids: np.ndarray, classes: list[str], meta: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """The k largest prediction sets on val_a with their labels and quality flags (uncertain cases)."""
    order = np.argsort(-res["set_size"], kind="stable")[:k]
    flags = [c for c in ("static", "burst", "drift", "electrodes", "noisy", "paced") if c in meta.columns]
    rows = []
    for i in order:
        rows.append(
            {
                "ecg_id": int(ids[i]),
                "set_size": int(res["set_size"][i]),
                "set": ",".join(c for c, s in zip(classes, res["sets_a"][i], strict=True) if s),
                **{f: bool(meta.loc[ids[i], f]) for f in flags},
            }
        )
    return pd.DataFrame(rows)


def run(
    run_dir: Path,
    meta: pd.DataFrame,
    target_recall: float,
    logits_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
) -> tuple[dict, pd.DataFrame, dict]:
    """Load the run's stored val_a / val_b predictions and apply ``calibrate_and_control`` (evaluated on val_a, or on
    (logits_eval, y_eval) in the frozen final evaluation). This module is the only reader of val_b."""
    za, zb = np.load(run_dir / "preds_val_a.npz"), np.load(run_dir / "preds_val_b.npz")
    classes = [str(c) for c in za["classes"]]
    res = calibrate_and_control(
        za["logits"],
        za["y"].astype(int),
        za["ids"],
        zb["logits"],
        zb["y"].astype(int),
        target_recall,
        logits_eval=logits_eval,
        y_eval=y_eval,
    )
    if logits_eval is not None:
        return {}, pd.DataFrame(), res
    sex = meta.loc[za["ids"], "sex_label"].to_numpy()
    row = summary_row(run_dir.name, res, sex, target_recall)
    return row, largest_sets(res, za["ids"], classes, meta), res


__all__ = ["calibrate_and_control", "summary_row", "largest_sets", "run"]


def required_files(run_dir: Path) -> list[Path]:
    """Stored predictions ``run`` reads (val_a for the temperature, val_b for the CRC calibration)."""
    return [run_dir / "preds_val_a.npz", run_dir / "preds_val_b.npz"]
