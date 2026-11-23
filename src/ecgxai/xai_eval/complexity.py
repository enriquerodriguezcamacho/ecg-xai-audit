"""Complexity of a map (SPEC §9): Gini and entropy of |A| over the (7, T) features (Chalasani et al. 2020 / Bhatt et al.
2020)."""

import numpy as np
from torch import Tensor


def _p(a: Tensor) -> np.ndarray:
    v = np.abs(a.double().flatten(1).numpy())
    return v / np.maximum(v.sum(1, keepdims=True), 1e-300)


def gini(a: Tensor) -> np.ndarray:
    """(N,) Gini coefficient of |A| (0 = uniform, -> 1 = concentrated)."""
    v = np.sort(_p(a), axis=1)
    n = v.shape[1]
    idx = np.arange(1, n + 1)
    return ((2 * idx - n - 1) * v).sum(1) / (n * np.maximum(v.sum(1), 1e-300))


def entropy(a: Tensor) -> np.ndarray:
    """(N,) Shannon entropy (nats) of |A| normalised to a distribution."""
    p = _p(a)
    return -(np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0)).sum(1)
