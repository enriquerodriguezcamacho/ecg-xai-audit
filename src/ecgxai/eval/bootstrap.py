"""Patient-level (cluster) bootstrap (SPEC §7, .claude/rules/eval-statistics.md): 1000 resamples, seed 0."""

from collections.abc import Callable

import numpy as np

Metric = Callable[[np.ndarray, np.ndarray], float]


def _resamples(cluster_ids: np.ndarray, y: np.ndarray, n: int, seed: int):
    """Yield row-index arrays of patient resamples; a resample where a class has no positive is redrawn."""
    clusters, inv = np.unique(cluster_ids, return_inverse=True)
    rows_of = [np.flatnonzero(inv == c) for c in range(len(clusters))]
    has_pos_any = y.sum(axis=0) > 0
    rng = np.random.default_rng(seed)
    produced = 0
    attempts = 0
    while produced < n:
        attempts += 1
        if attempts > 100 * n:
            raise RuntimeError("could not draw resamples with a positive in every class")
        pick = rng.integers(0, len(clusters), len(clusters))
        idx = np.concatenate([rows_of[c] for c in pick])
        if ((y[idx].sum(axis=0) > 0) | ~has_pos_any).all():
            produced += 1
            yield idx


def bootstrap_ci(
    metric: Metric,
    y: np.ndarray,
    p: np.ndarray,
    cluster_ids: np.ndarray,
    n: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """(point estimate on all data, percentile CI low, high) resampling patients."""
    point = float(metric(y, p))
    stats = np.array([metric(y[i], p[i]) for i in _resamples(np.asarray(cluster_ids), y, n, seed)])
    return point, float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def paired_bootstrap_diff(
    metric: Metric, y: np.ndarray, p1: np.ndarray, p2: np.ndarray, cluster_ids: np.ndarray, n: int = 1000, seed: int = 0
) -> dict:
    """metric(p1) - metric(p2) with a percentile CI and a two-sided bootstrap p-value; the same resampled indices are
    used for both score sets."""
    diff = float(metric(y, p1) - metric(y, p2))
    d = np.array([metric(y[i], p1[i]) - metric(y[i], p2[i]) for i in _resamples(np.asarray(cluster_ids), y, n, seed)])
    if np.all(d == 0):
        pval = 1.0
    else:
        pval = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return {"diff": diff, "ci_low": float(np.quantile(d, 0.025)), "ci_high": float(np.quantile(d, 0.975)), "p": pval}
