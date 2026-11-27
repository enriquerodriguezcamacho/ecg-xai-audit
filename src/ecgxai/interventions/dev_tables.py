"""Development (val_a) before/after tables for the retraining interventions, from the stored predictions of finished
runs (SPEC §11.1 ROAR rows, §11.2 R6 summary, §11.3 R7/R8 subsets; PREREGISTRATION P8.2-P8.4). No fold 10.

Every function takes the val_a predictions explicitly; thresholds (TPR / FPR) are the F1-optimal val_a thresholds of
each run (``choose_thresholds``), so TPR-based numbers are in-sample development numbers and are labelled as such.
Paired comparisons resample patients and reuse the same indices for both members (eval-statistics rules).
"""

import numpy as np
import pandas as pd

from ecgxai.eval.bootstrap import _resamples
from ecgxai.eval.metrics import choose_thresholds, macro_auroc, per_class_auroc


def macro_ci(y: np.ndarray, p: np.ndarray, patients: np.ndarray, n: int, seed: int) -> tuple[float, float, float]:
    """Macro AUROC with a patient-bootstrap 95 % percentile CI."""
    stats = [macro_auroc(y[i], p[i]) for i in _resamples(patients, y, n, seed)]
    return float(macro_auroc(y, p)), float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def diff_vs_reference(
    y: np.ndarray, p: np.ndarray, refs: list[np.ndarray], patients: np.ndarray, n: int, seed: int
) -> dict:
    """macro AUROC(p) - mean_r macro AUROC(refs[r]), paired over the same patient resamples; two-sided p-value."""
    point = macro_auroc(y, p) - np.mean([macro_auroc(y, r) for r in refs])
    d = np.array(
        [
            macro_auroc(y[i], p[i]) - np.mean([macro_auroc(y[i], r[i]) for r in refs])
            for i in _resamples(patients, y, n, seed)
        ]
    )
    pval = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return {
        "diff": float(point),
        "ci_low": float(np.quantile(d, 0.025)),
        "ci_high": float(np.quantile(d, 0.975)),
        "p_value": pval,
    }


def tpr_fpr(y: np.ndarray, p: np.ndarray, thr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(C,) TPR and FPR at per-class thresholds (NaN where a group has no positives / negatives)."""
    pred = p >= thr[None, :]
    pos, neg = y == 1, y == 0
    with np.errstate(invalid="ignore", divide="ignore"):
        tpr = (pred & pos).sum(0) / pos.sum(0)
        fpr = (pred & neg).sum(0) / neg.sum(0)
    return tpr.astype(float), fpr.astype(float)


def _rates_pred(y: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos, neg = y == 1, y == 0
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((pred & pos).sum(0) / pos.sum(0)).astype(float), ((pred & neg).sum(0) / neg.sum(0)).astype(float)


def fairness_summary(
    y: np.ndarray,
    p: np.ndarray,
    ids: np.ndarray,
    meta: pd.DataFrame,
    allowed: np.ndarray | None = None,
    thr: np.ndarray | None = None,
    pred: np.ndarray | None = None,
) -> dict:
    """SPEC §11.2 summary columns on val_a: macro AUROC overall, by sex and age, max TPR gap F-M and max equalised-odds
    difference over classes, at the run's val_a thresholds (in-sample, development). ``thr`` (C,): thresholds already
    chosen on val_a (frozen final evaluation); None -> chosen here on (y, p), which must be val_a. ``pred`` (N, C)
    bool: decisions of a post-processing mitigation (ThresholdOptimizer) used instead of p >= thr."""
    if pred is None and thr is None:
        thr = choose_thresholds(y, p, ids=ids, allowed=allowed)  # val_a ids only (allowed defaults to make_splits)
    sex = meta.loc[ids, "sex_label"].to_numpy()
    age = meta.loc[ids, "age_clipped"].to_numpy(float)
    f, m = sex == "female", sex == "male"
    if pred is None:
        pred = p >= thr[None, :]
    tf, ff = _rates_pred(y[f], pred[f])
    tm, fm = _rates_pred(y[m], pred[m])
    tp, fp, fn = (pred & (y == 1)).sum(0), (pred & (y == 0)).sum(0), (~pred & (y == 1)).sum(0)
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
    return {
        "macro_auroc": macro_auroc(y, p),
        "auroc_F": macro_auroc(y[f], p[f]),
        "auroc_M": macro_auroc(y[m], p[m]),
        "auroc_ge80": macro_auroc(y[age >= 80], p[age >= 80]),
        "auroc_lt60": macro_auroc(y[age < 60], p[age < 60]),
        "max_tpr_gap_FM": float(np.nanmax(np.abs(tf - tm))),
        "max_eod": float(np.nanmax(np.maximum(np.abs(tf - tm), np.abs(ff - fm)))),
        "macro_f1": float(np.nanmean(f1)),
    }


def subset_auroc(
    y: np.ndarray, p: np.ndarray, mask: np.ndarray, patients: np.ndarray, n: int, seed: int
) -> tuple[float, float, float, int]:
    """Macro AUROC with CI on the rows in ``mask`` and their count."""
    m = np.asarray(mask, bool)
    point, lo, hi = macro_ci(y[m], p[m], patients[m], n, seed)
    return point, lo, hi, int(m.sum())


def per_class(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return per_class_auroc(y, p)


__all__ = ["macro_ci", "diff_vs_reference", "tpr_fpr", "fairness_summary", "subset_auroc", "per_class"]


def _tpr_gap(y: np.ndarray, p: np.ndarray, thr: np.ndarray, female: np.ndarray, male: np.ndarray) -> float:
    tf, _ = tpr_fpr(y[female], p[female], thr)
    tm, _ = tpr_fpr(y[male], p[male], thr)
    return float(np.nanmax(np.abs(tf - tm)))


def pooled_p83(y, pairs, ids, meta, patients, n, seed, allowed=None, thresholds=None) -> dict:
    """D-033 pooled P8.3 statistic over seed pairs [(p_base, p_mitigated), ...] on val_a: mean relative max-TPR-gap
    drop and mean macro-AUROC drop, with one patient-bootstrap CI that reuses the same resample for every pair.
    Thresholds are each model's F1-optimal val_a thresholds, fixed across resamples."""
    sex = meta.loc[ids, "sex_label"].to_numpy()
    thr = thresholds or [
        (choose_thresholds(y, b, ids=ids, allowed=allowed), choose_thresholds(y, m, ids=ids, allowed=allowed))
        for b, m in pairs
    ]

    def stat(i):
        f, ma = sex[i] == "female", sex[i] == "male"
        drops, auc = [], []
        for (b, m), (tb, tm) in zip(pairs, thr, strict=True):
            gb, gm = _tpr_gap(y[i], b[i], tb, f, ma), _tpr_gap(y[i], m[i], tm, f, ma)
            drops.append(1 - gm / gb if gb > 0 else np.nan)
            auc.append(macro_auroc(y[i], b[i]) - macro_auroc(y[i], m[i]))
        return np.nanmean(drops), np.mean(auc)

    point = stat(np.arange(len(y)))
    boot = np.array([stat(i) for i in _resamples(patients, y, n, seed)])
    return {
        "mean_rel_tpr_gap_drop": float(point[0]),
        "drop_ci_low": float(np.nanquantile(boot[:, 0], 0.025)),
        "drop_ci_high": float(np.nanquantile(boot[:, 0], 0.975)),
        "mean_macro_auroc_drop": float(point[1]),
    }


def pooled_p84(y, pairs, noisy, clean, patients, n, seed) -> dict:
    """D-033 pooled P8.4 statistic over seed pairs [(p_base, p_augmented), ...]: mean noisy-subset macro-AUROC gain
    (augmented - base) with one patient-bootstrap CI (same resample for every pair), and mean clean-subset drop."""
    yn, pn = y[noisy], patients[noisy]

    def gain(i):
        return np.mean([macro_auroc(yn[i], m[noisy][i]) - macro_auroc(yn[i], b[noisy][i]) for b, m in pairs])

    point = gain(np.arange(len(yn)))
    boot = np.array([gain(i) for i in _resamples(pn, yn, n, seed)])
    clean_drop = np.mean([macro_auroc(y[clean], b[clean]) - macro_auroc(y[clean], m[clean]) for b, m in pairs])
    return {
        "mean_noisy_gain": float(point),
        "gain_ci_low": float(np.quantile(boot, 0.025)),
        "gain_ci_high": float(np.quantile(boot, 0.975)),
        "mean_clean_auroc_drop": float(clean_drop),
    }
