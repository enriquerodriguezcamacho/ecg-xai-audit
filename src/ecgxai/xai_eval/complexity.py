"""Complexity of a map (SPEC §9): Gini and entropy of |A| over the (7, T) features (Chalasani et al. 2020 / Bhatt et al.
2020). Temporal maps (Grad-CAM: one map repeated over the 7 groups) use the temporal marginal (``temporal=True``),
as for every other cross-method comparison (SPEC §9)."""

import numpy as np
from torch import Tensor


def _p(a: Tensor, temporal: bool = False) -> np.ndarray:
    a = a.detach().cpu().double()
    v = np.abs((a.sum(1) if temporal else a.flatten(1)).numpy())
    return v / np.maximum(v.sum(1, keepdims=True), 1e-300)


def gini(a: Tensor, temporal: bool = False) -> np.ndarray:
    """(N,) Gini of |A| (0 = uniform, -> 1 = concentrated); a (N, 7, T); temporal -> over the (T,) marginal."""
    v = np.sort(_p(a, temporal), axis=1)
    n = v.shape[1]
    idx = np.arange(1, n + 1)
    return ((2 * idx - n - 1) * v).sum(1) / (n * np.maximum(v.sum(1), 1e-300))


def entropy(a: Tensor, temporal: bool = False) -> np.ndarray:
    """(N,) Shannon entropy (nats) of |A| normalised to a distribution; temporal -> over the (T,) marginal."""
    p = _p(a, temporal)
    return -(np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0)).sum(1)
