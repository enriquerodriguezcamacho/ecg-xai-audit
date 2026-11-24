"""Control "explanations" (SPEC §8.2; Adebayo et al. 2018): random, input (amplitude) and edge detector."""

import numpy as np
import torch
from torch import Tensor, nn

from ecgxai.leads import GROUPS, INDEPENDENT, aggregate_groups, to_independent
from ecgxai.xai.base import Explanation, XAIContext

_PRECORDIAL_IDX = [INDEPENDENT.index(g) for g in GROUPS[1:]]


def random_map(model: nn.Module, x: Tensor, targets: Tensor, ctx: XAIContext) -> Explanation:
    """Gaussian map seeded per (ctx.seed, ecg_id), so it does not depend on batching."""
    a = torch.stack(
        [torch.from_numpy(np.random.default_rng([ctx.seed, int(i)]).standard_normal(x.shape[1:])) for i in ctx.ids]
    ).to(device=x.device, dtype=x.dtype)  # drawn on CPU, per id
    return Explanation("random", "contribution", a, aggregate_groups(a, "contribution").float())


def input_map(model: nn.Module, x: Tensor, targets: Tensor, ctx: XAIContext | None = None) -> Explanation:
    """a = x (amplitude control)."""
    a = x.clone()
    return Explanation("input", "contribution", a, aggregate_groups(a, "contribution").float())


def edge_map(model: nn.Module, x: Tensor, targets: Tensor, ctx: XAIContext | None = None) -> Explanation:
    """a = abs(x[t] - x[t-1]) (0 at t = 0); group map from the independent leads (limb: L2 of I and II)."""
    d = torch.zeros_like(x)
    d[..., 1:] = (x[..., 1:] - x[..., :-1]).abs()
    u = to_independent(d)
    limb = u[:, [INDEPENDENT.index("I"), INDEPENDENT.index("II")]].norm(dim=1, keepdim=True)
    gt = torch.cat([limb, u[:, _PRECORDIAL_IDX]], dim=1)
    return Explanation("edge", "sensitivity", d, gt.float())


__all__ = ["random_map", "input_map", "edge_map"]
