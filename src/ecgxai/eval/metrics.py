"""Discrimination metrics (SPEC §7). Inputs: y (N, C) binary, p (N, C) scores; per-class arrays where meaningful."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def per_class_auroc(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """(C,) AUROC per class (NaN for a class without both labels)."""
    out = np.full(y.shape[1], np.nan)
    for k in range(y.shape[1]):
        if 0 < y[:, k].sum() < len(y):
            out[k] = roc_auc_score(y[:, k], p[:, k])
    return out


def macro_auroc(y: np.ndarray, p: np.ndarray) -> float:
    """Unweighted mean of the per-class AUROCs."""
    return float(np.nanmean(per_class_auroc(y, p)))


def macro_auprc(y: np.ndarray, p: np.ndarray) -> float:
    """Unweighted mean of the per-class average precision."""
    return float(np.mean([average_precision_score(y[:, k], p[:, k]) for k in range(y.shape[1])]))


def fmax(y: np.ndarray, p: np.ndarray) -> float:
    """Sample-centric Fmax (CAFA; Strodthoff et al. 2021): max over thresholds of 2PR / (P + R), with precision averaged
    over samples that have at least one prediction >= t and recall averaged over all samples."""
    y = np.asarray(y, bool)
    best = 0.0
    for t in np.unique(p):
        pred = p >= t
        has = pred.any(axis=1)
        if not has.any():
            continue
        tp = (pred & y).sum(axis=1)
        prec = (tp[has] / pred[has].sum(axis=1)).mean()
        rec = (tp / np.maximum(y.sum(axis=1), 1)).mean()
        if prec + rec > 0:
            best = max(best, 2 * prec * rec / (prec + rec))
    return float(best)


def f1_at(y: np.ndarray, p: np.ndarray, thr: np.ndarray) -> np.ndarray:
    """(C,) F1 per class at thresholds ``thr`` (predict positive when p >= thr)."""
    y = np.asarray(y, bool)
    pred = p >= np.asarray(thr)[None, :]
    tp = (pred & y).sum(axis=0)
    denom = pred.sum(axis=0) + y.sum(axis=0)
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def check_val_a(ids: np.ndarray, allowed: np.ndarray | None = None) -> None:
    """Raise unless every id is a val_a id (``allowed`` defaults to ``make_splits(load_meta())["val_a"]``)."""
    if allowed is None:
        from ecgxai.data.cache import load_meta
        from ecgxai.data.splits import make_splits

        allowed = make_splits(load_meta())["val_a"]
    if not np.isin(np.asarray(ids), np.asarray(allowed)).all():
        raise ValueError("this function may only be fitted on val_a ids (.claude/rules/data-leakage.md)")


def choose_thresholds(
    y_val_a: np.ndarray, p_val_a: np.ndarray, *, ids: np.ndarray, allowed: np.ndarray | None = None
) -> np.ndarray:
    """(C,) per-class F1-optimal thresholds, chosen on val_a only (candidates: the observed scores).

    ``ids`` (N,) are the ecg_ids of the rows and must all be val_a ids (``allowed``, default from make_splits).
    """
    if len(ids) != len(y_val_a):
        raise ValueError("ids must align with y_val_a")
    check_val_a(ids, allowed)
    thr = np.zeros(y_val_a.shape[1])
    for k in range(y_val_a.shape[1]):
        cands = np.unique(p_val_a[:, k])
        f1 = [f1_at(y_val_a[:, [k]], p_val_a[:, [k]], np.array([t]))[0] for t in cands]
        thr[k] = cands[int(np.argmax(f1))]
    return thr
