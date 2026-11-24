"""Deletion / insertion curves (Samek et al. 2017; Petsiuk et al. 2018) on 7 groups x 100 chunks of 10 samples, with
physically consistent removal (replace_groups) and a random-ranking floor (SPEC §9, P3)."""

import numpy as np
import torch
from torch import Tensor, nn

from ecgxai.leads import GROUPS
from ecgxai.perturb import replace_groups

CHUNK = 10
MIN_GAP = 0.1  # samples with abs(f(x) - f(b)) < 0.1 are excluded (and counted)


@torch.no_grad()
def _logit(model: nn.Module, x: Tensor, targets: Tensor) -> Tensor:
    return model(x)[torch.arange(len(x), device=x.device), targets.to(x.device)]


def _features(gt: Tensor, chunk: int) -> Tensor:
    """(N, 7 * T // chunk) chunk sums of a group-time map."""
    n, g, t = gt.shape
    return gt.reshape(n, g, t // chunk, chunk).sum(-1).flatten(1)


def _masks_from_order(order: np.ndarray, n_on: int, g: int, t: int, chunk: int) -> Tensor:
    """(7, T) bool mask with the first ``n_on`` features of ``order`` switched on."""
    m = torch.zeros(g * (t // chunk), dtype=torch.bool)
    m[torch.from_numpy(order[:n_on].copy())] = True
    return m.reshape(g, t // chunk).repeat_interleave(chunk, dim=1)


def deletion_curve(
    model: nn.Module,
    x: Tensor,
    gt_map: Tensor,
    targets: Tensor,
    strategy: str,
    *,
    train_mean_mv,
    chunk: int = CHUNK,
    steps: int = 21,
    mode: str = "deletion",
    order: str = "signed",
    donors=None,
    rankings: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalised curves (N, steps): (f(x_k) - f(b)) / (f(x) - f(b)), k = fraction of features removed (deletion,
    most relevant first) or inserted into the fully removed baseline (insertion).

    Returns (curves, valid) where ``valid`` (N,) is False for samples with abs(f(x) - f(b)) < 0.1 (curves NaN there).
    ``rankings`` (N, F) overrides the map ordering (random floor).
    """
    model.eval()
    n, g, t = x.shape[0], len(GROUPS), x.shape[-1]
    feats = _features(gt_map.detach().cpu().double(), chunk)  # rankings on CPU (numpy argsort)
    if rankings is None:
        key = feats if order == "signed" else feats.abs()
        rankings = np.argsort(-key.numpy(), axis=1, kind="stable")
    full = torch.ones(n, g, t, dtype=torch.bool, device=x.device)
    kw = {"train_mean_mv": torch.as_tensor(train_mean_mv, dtype=x.dtype, device=x.device), "donor": donors}
    b = replace_groups(x, full, strategy, **kw)
    fx, fb = _logit(model, x, targets), _logit(model, b, targets)
    gap = fx - fb
    valid = (gap.abs() >= MIN_GAP).cpu().numpy()
    fractions = np.linspace(0, 1, steps)
    nf = feats.shape[1]
    out = np.full((n, steps), np.nan)
    for s, frac in enumerate(fractions):
        k = int(round(frac * nf))
        masks = torch.stack([_masks_from_order(rankings[i], k, g, t, chunk) for i in range(n)]).to(x.device)
        if mode == "deletion":
            xk = replace_groups(x, masks, strategy, **kw)
        else:  # insertion: start from the fully removed record and restore the top-k features
            xk = replace_groups(x, ~masks, strategy, **kw)
        out[:, s] = (
            ((_logit(model, xk, targets) - fb) / gap.where(gap != 0, torch.ones_like(gap))).detach().cpu().numpy()
        )
    out[~valid] = np.nan
    return out, valid


def random_floor(
    model: nn.Module,
    x: Tensor,
    targets: Tensor,
    strategy: str,
    *,
    train_mean_mv,
    n_rankings: int = 10,
    seed: int = 0,
    chunk: int = CHUNK,
    steps: int = 21,
    mode: str = "deletion",
    donors=None,
    ids: np.ndarray | None = None,
) -> np.ndarray:
    """(n_rankings, N, steps) curves for random feature orders (the floor any map must beat).

    With ``ids`` (N,) the order of ranking r for a record is seeded by (seed, ecg_id, r), so the floor of a record does
    not depend on its batch (checkpointed battery); without ids one sequential generator is used (toy use)."""
    rng = np.random.default_rng(seed)
    nf = len(GROUPS) * (x.shape[-1] // chunk)

    def order(i: int, r: int) -> np.ndarray:
        if ids is None:
            return rng.permutation(nf)
        return np.random.default_rng([seed, int(ids[i]), r]).permutation(nf)

    gt0 = torch.zeros(x.shape[0], len(GROUPS), x.shape[-1])
    return np.stack(
        [
            deletion_curve(
                model,
                x,
                gt0,
                targets,
                strategy,
                train_mean_mv=train_mean_mv,
                chunk=chunk,
                steps=steps,
                mode=mode,
                donors=donors,
                rankings=np.stack([order(i, r) for i in range(len(x))]),
            )[0]
            for r in range(n_rankings)
        ]
    )


def curve_auc(curves: np.ndarray) -> np.ndarray:
    """(N,) trapezoidal area under normalised curves on [0, 1] (NaN rows stay NaN)."""
    xs = np.linspace(0, 1, curves.shape[-1])
    return np.trapezoid(curves, xs, axis=-1)
