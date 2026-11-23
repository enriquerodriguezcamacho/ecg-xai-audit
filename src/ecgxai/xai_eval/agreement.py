"""Agreement between two maps and seed stability (SPEC §9; P5)."""

import itertools

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from torch import Tensor

from ecgxai.xai_eval.levels import at_level, k_of


def _topk(v: np.ndarray, k: int) -> set:
    return set(np.argsort(-v)[:k].tolist())


def rank_agreement(
    a1: Tensor, a2: Tensor, level: str, seg: Tensor | None = None, k: int | None = None, temporal: bool = False
) -> dict[str, np.ndarray]:
    """Per-sample Spearman and Kendall of |maps|, top-k overlap of |maps| and sign agreement on the shared top-k.

    Returns dict of (N,) arrays: spearman, kendall, topk, sign_topk (fraction of shared top-k features with equal sign).
    """
    f1, f2 = at_level(a1, level, seg, temporal), at_level(a2, level, seg, temporal)
    k = k or k_of(level, f1.shape[1])
    out = {"spearman": [], "kendall": [], "topk": [], "sign_topk": []}
    for v1, v2 in zip(f1, f2, strict=True):
        a, b = np.abs(v1), np.abs(v2)
        out["spearman"].append(spearmanr(a, b).statistic)
        out["kendall"].append(kendalltau(a, b).statistic)
        t1, t2 = _topk(a, k), _topk(b, k)
        shared = sorted(t1 & t2)
        out["topk"].append(len(shared) / k)
        out["sign_topk"].append(np.mean(np.sign(v1[shared]) == np.sign(v2[shared])) if shared else np.nan)
    return {m: np.asarray(v, dtype=float) for m, v in out.items()}


def seed_stability(
    maps_by_seed: dict[int, Tensor], level: str, seg: Tensor | None = None, temporal: bool = False
) -> pd.DataFrame:
    """All seed pairs: columns seed_a, seed_b, sample, spearman, kendall, topk, sign_topk."""
    rows = []
    for a, b in itertools.combinations(sorted(maps_by_seed), 2):
        r = rank_agreement(maps_by_seed[a], maps_by_seed[b], level, seg, temporal=temporal)
        for i in range(len(r["spearman"])):
            rows.append({"seed_a": a, "seed_b": b, "sample": i, **{m: v[i] for m, v in r.items()}})
    return pd.DataFrame(rows)
