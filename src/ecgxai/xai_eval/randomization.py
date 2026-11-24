"""Model- and data-randomisation sanity checks (Adebayo et al. 2018; Hedström et al. 2023 for MPRT
variants; SPEC §9, P2).

Similarities are computed on the (N, 7, T) group-time maps (temporal marginal for Grad-CAM)."""

import copy

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch import Tensor, nn

from ecgxai.xai_eval.levels import at_level, k_of

ORDER = ("head", "stage4", "stage3", "stage2", "stage1", "stem")


def _inner(model: nn.Module) -> nn.Module:
    return getattr(model, "model", model)


def _similarity(a0: np.ndarray, a1: np.ndarray, k: int) -> dict[str, np.ndarray]:
    out = {"spearman_abs": [], "spearman_signed": [], "top10_iou": []}
    for v0, v1 in zip(a0, a1, strict=True):
        out["spearman_abs"].append(spearmanr(np.abs(v0), np.abs(v1)).statistic)
        out["spearman_signed"].append(spearmanr(v0, v1).statistic)
        t0, t1 = set(np.argsort(-np.abs(v0))[:k]), set(np.argsort(-np.abs(v1))[:k])
        out["top10_iou"].append(len(t0 & t1) / len(t0 | t1))
    return {m: np.asarray(v, float) for m, v in out.items()}


def _reinit(module: nn.Module, generator_seed: int) -> None:
    """Re-initialise conv / linear weights with their default init; BatchNorm (incl. running stats) unchanged.

    Runs inside ``torch.random.fork_rng`` so the global torch RNG (used by stochastic explainers) is left untouched.
    The new weights are drawn on CPU and moved back, so the re-initialisation is the same on CPU and GPU and does not
    touch the CUDA generator.
    """
    params = list(module.parameters())
    device = params[0].device if params else torch.device("cpu")
    module.to("cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(generator_seed)
        for m in module.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                m.reset_parameters()
    module.to(device)


def cascading_mprt(
    model: nn.Module,
    explainer,
    x: Tensor,
    targets: Tensor,
    ctx=None,
    order: tuple[str, ...] = ORDER,
    seed: int = 0,
    temporal: bool = False,
) -> pd.DataFrame:
    """Randomise blocks cumulatively from the head down; columns step, block, sample, spearman_abs, spearman_signed,
    top10_iou (vs the original model's map, level time)."""
    a0 = at_level(explainer(model, x, targets, ctx).group_time, "time", temporal=temporal)
    k = k_of("time", a0.shape[1])
    m = copy.deepcopy(model).eval()
    blocks = _inner(m).blocks_for_randomisation()
    rows = []
    for step, name in enumerate(order, 1):
        _reinit(blocks[name], seed + step)
        a1 = at_level(explainer(m, x, targets, ctx).group_time, "time", temporal=temporal)
        sim = _similarity(a0, a1, k)
        rows += [{"step": step, "block": name, "sample": i, **{s: v[i] for s, v in sim.items()}} for i in range(len(x))]
    return pd.DataFrame(rows)


def label_randomization(
    explainer,
    model_real: nn.Module,
    model_shuffled: nn.Module,
    x: Tensor,
    targets: Tensor,
    ctx=None,
    temporal: bool = False,
) -> pd.DataFrame:
    """Similarity of the real model's maps to those of the label-randomised model (R4); columns sample + metrics."""
    a0 = at_level(explainer(model_real, x, targets, ctx).group_time, "time", temporal=temporal)
    a1 = at_level(explainer(model_shuffled, x, targets, ctx).group_time, "time", temporal=temporal)
    sim = _similarity(a0, a1, k_of("time", a0.shape[1]))
    return pd.DataFrame({"sample": np.arange(len(x)), **sim})


def random_logit(
    model: nn.Module,
    explainer,
    x: Tensor,
    targets: Tensor,
    y_true: np.ndarray,
    ctx=None,
    seed: int = 0,
    temporal: bool = False,
) -> np.ndarray:
    """(N,) Spearman(|A_target|, |A_c'|) with c' drawn among the classes negative for the record and different from
    the explained target (NaN if none). Records without a candidate are dropped through ``ctx.subset``, so
    record-aligned context (ids, R peaks) stays aligned."""
    tgt = (targets.detach().cpu().numpy() if isinstance(targets, Tensor) else np.asarray(targets)).reshape(-1)
    ids = np.asarray(ctx.ids) if ctx is not None else None
    seq = np.random.default_rng(seed)  # only without a context (toy use); with ctx, c' is seeded per (seed, ecg_id)
    other = []
    for n, (y, t) in enumerate(zip(np.asarray(y_true), tgt, strict=True)):
        cand = np.flatnonzero((y == 0) & (np.arange(len(y)) != t))
        rng = np.random.default_rng([seed, int(ids[n])]) if ids is not None else seq
        other.append(int(rng.choice(cand)) if len(cand) else -1)
    other = torch.tensor(other, dtype=torch.long, device=x.device)
    a0 = at_level(explainer(model, x, targets, ctx).group_time, "time", temporal=temporal)
    ok = other >= 0
    out = np.full(len(x), np.nan)
    if ok.any():
        sub_ctx = ctx.subset(ok.cpu().numpy()) if ctx is not None else None
        a1 = at_level(explainer(model, x[ok], other[ok], sub_ctx).group_time, "time", temporal=temporal)
        okn = ok.cpu().numpy()
        out[okn] = [spearmanr(np.abs(p), np.abs(q)).statistic for p, q in zip(a0[okn], a1, strict=True)]
    return out
