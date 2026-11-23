"""Aggregation of per-sample XAI metrics (PREREGISTRATION P0, .claude/rules/eval-statistics.md): median, IQR,
skewness, kurtosis, n, worst class, and patient-level bootstrap CIs (resampling patients, percentile CI). The
bootstrap settings come from configs/prereg.yaml P0; metric modules never aggregate.
"""

from collections.abc import Callable

import numpy as np
from scipy.stats import kurtosis, skew

from ecgxai.eval.bootstrap import _resamples


def summarize(v: np.ndarray) -> dict:
    """Distribution summary of a per-sample metric; NaNs are dropped and counted."""
    v = np.asarray(v, float)
    ok = v[np.isfinite(v)]
    if not len(ok):
        return {
            "n": 0,
            "n_nan": int(len(v)),
            "median": np.nan,
            "q25": np.nan,
            "q75": np.nan,
            "iqr": np.nan,
            "skewness": np.nan,
            "kurtosis": np.nan,
            "mean": np.nan,
        }
    q25, med, q75 = np.quantile(ok, [0.25, 0.5, 0.75])
    return {
        "n": int(len(ok)),
        "n_nan": int(len(v) - len(ok)),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "skewness": float(skew(ok)) if len(ok) > 2 else np.nan,
        "kurtosis": float(kurtosis(ok)) if len(ok) > 3 else np.nan,
        "mean": float(ok.mean()),
    }


def worst_class(v: np.ndarray, classes: np.ndarray, higher_is_better: bool) -> tuple[str, float]:
    """Class with the worst median (lowest if higher is better) and that median."""
    v, classes = np.asarray(v, float), np.asarray(classes)
    meds = {c: np.nanmedian(v[classes == c]) for c in np.unique(classes) if np.isfinite(v[classes == c]).any()}
    if not meds:
        return "", np.nan
    c = min(meds, key=meds.get) if higher_is_better else max(meds, key=meds.get)
    return str(c), float(meds[c])


def _boot(stat: Callable[[np.ndarray], float], n_rows: int, patients: np.ndarray, n: int, seed: int) -> np.ndarray:
    ones = np.ones((n_rows, 1))
    return np.array([stat(i) for i in _resamples(np.asarray(patients), ones, n, seed)])


def bootstrap_stat_ci(
    stat: Callable[[np.ndarray], float], n_rows: int, patients: np.ndarray, n: int, seed: int, ci_level: float
) -> tuple[float, float, float]:
    """(stat on all rows, percentile CI) of ``stat(row_indices)`` over patient resamples."""
    point = stat(np.arange(n_rows))
    b = _boot(stat, n_rows, patients, n, seed)
    a = (1 - ci_level) / 2
    return float(point), float(np.nanquantile(b, a)), float(np.nanquantile(b, 1 - a))


def median_ci(v: np.ndarray, patients: np.ndarray, n: int, seed: int, ci_level: float) -> tuple[float, float, float]:
    """Median of a per-sample metric with a patient-bootstrap percentile CI (NaNs ignored)."""
    v = np.asarray(v, float)
    return bootstrap_stat_ci(lambda i: np.nanmedian(v[i]), len(v), patients, n, seed, ci_level)


def paired_diff_ci(
    v1: np.ndarray, v2: np.ndarray, patients: np.ndarray, n: int, seed: int, ci_level: float, stat: str
) -> tuple[float, float, float]:
    """``stat`` ("mean" | "median") of v1 - v2 (paired per sample) with a patient-bootstrap CI; the same resampled
    rows are used for both members of the pair."""
    d = np.asarray(v1, float) - np.asarray(v2, float)
    f = {"mean": np.nanmean, "median": np.nanmedian}[stat]
    return bootstrap_stat_ci(lambda i: f(d[i]), len(d), patients, n, seed, ci_level)


__all__ = ["summarize", "worst_class", "bootstrap_stat_ci", "median_ci", "paired_diff_ci"]
