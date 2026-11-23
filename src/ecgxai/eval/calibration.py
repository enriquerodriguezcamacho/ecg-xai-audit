"""Calibration: ECE, Brier, per-class temperature scaling (fitted on val_a only; SPEC §7)."""

import numpy as np
from scipy.optimize import minimize_scalar


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> np.ndarray:
    """(C,) expected calibration error per class with equal-width bins on [0, 1]."""
    edges = np.linspace(0, 1, n_bins + 1)
    out = np.zeros(y.shape[1])
    for k in range(y.shape[1]):
        b = np.clip(np.digitize(p[:, k], edges[1:-1]), 0, n_bins - 1)
        for j in range(n_bins):
            sel = b == j
            if sel.any():
                out[k] += sel.mean() * abs(p[sel, k].mean() - y[sel, k].mean())
    return out


def brier(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """(C,) mean squared error between probability and label."""
    return ((p - y) ** 2).mean(axis=0)


def _nll(t: float, z: np.ndarray, y: np.ndarray) -> float:
    s = z / t
    return float(np.mean(np.logaddexp(0, s) - y * s))


def fit_temperature(
    logits_val_a: np.ndarray, y_val_a: np.ndarray, *, ids: np.ndarray, allowed: np.ndarray | None = None
) -> np.ndarray:
    """(C,) per-class temperatures minimising the binary NLL on val_a; ``ids`` must all be val_a ids."""
    from ecgxai.eval.metrics import check_val_a

    if len(ids) != len(y_val_a):
        raise ValueError("ids must align with y_val_a")
    check_val_a(ids, allowed)
    return np.array(
        [
            minimize_scalar(_nll, bounds=(0.05, 20.0), method="bounded", args=(logits_val_a[:, k], y_val_a[:, k])).x
            for k in range(logits_val_a.shape[1])
        ]
    )


def apply_temperature(logits: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(N, C) calibrated probabilities sigmoid(logits / t)."""
    return 1 / (1 + np.exp(-logits / np.asarray(t)[None, :]))
