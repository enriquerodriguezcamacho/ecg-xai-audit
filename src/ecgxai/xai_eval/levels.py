"""Comparison levels (SPEC §9): time = (7, T) flattened; group_segment = (7, 6) cells; group = (7,) sums. Temporal maps
(Grad-CAM) are compared only at the temporal marginal (sum over groups)."""

import numpy as np
from torch import Tensor

from ecgxai.leads import group_segment

LEVELS = ("time", "group_segment", "group")
TOPK = {"time": 0.10, "group_segment": 5, "group": 2}  # top-k per level (time: fraction of features)


def at_level(gt: Tensor, level: str, seg: Tensor | None = None, temporal: bool = False) -> np.ndarray:
    """(N, F) features of a (N, 7, T) group-time map at ``level``; ``temporal`` uses the sum over groups (N, T)."""
    gt = gt.detach().cpu()  # comparisons are numpy on CPU; maps may come from a GPU explainer
    if temporal:
        if level != "time":
            raise ValueError("temporal maps are compared only at the temporal marginal")
        return gt.sum(1).double().numpy()
    if level == "time":
        return gt.double().flatten(1).numpy()
    if level == "group_segment":
        if seg is None:
            raise ValueError("group_segment needs seg (N, 6, T)")
        return group_segment(gt.double(), seg).flatten(1).numpy()
    if level == "group":
        return gt.double().sum(-1).numpy()
    raise ValueError(level)


def k_of(level: str, n_features: int) -> int:
    k = TOPK[level]
    return max(1, int(round(k * n_features))) if isinstance(k, float) else int(k)


__all__ = ["LEVELS", "TOPK", "at_level", "k_of"]
