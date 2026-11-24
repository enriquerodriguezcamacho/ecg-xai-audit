"""Sensitivity profiles (SPEC §8.3): per record, the L2 norm of the gradient with respect to the independent leads over
each (group, wave) cell; summarised per class with mean, quantiles and max."""

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from ecgxai.data.segments import WAVES
from ecgxai.leads import GROUPS, INDEPENDENT, independent_grad

GROUP_IDX = {
    "limb": [INDEPENDENT.index("I"), INDEPENDENT.index("II")],
    **{g: [INDEPENDENT.index(g)] for g in GROUPS[1:]},
}


BATCH = 16  # records per backward pass (3.7 GB RAM machine, SPEC §8.1 "batch over records")


def cell_sensitivity(model: nn.Module, x: Tensor, targets: Tensor, seg: Tensor, batch: int = BATCH) -> np.ndarray:
    """(N, 7, 6): L2 norm of d logit_target / d u over the group's independent leads and the wave's samples.

    x (N, 12, T) mV, targets (N,), seg (N, 6, T); gradients are taken ``batch`` records at a time."""
    model.eval()
    out = np.zeros((len(x), len(GROUPS), len(WAVES)))
    for k in range(0, len(x), batch):
        xg = x[k : k + batch].clone().requires_grad_(True)
        t = targets[k : k + batch]
        (g,) = torch.autograd.grad(model(xg)[torch.arange(len(xg), device=xg.device), t.to(xg.device)].sum(), xg)
        ig2 = independent_grad(g).double() ** 2  # (n, 8, T)
        s = seg[k : k + batch].to(xg.device).double()
        for gi, group in enumerate(GROUPS):
            sq = ig2[:, GROUP_IDX[group]].sum(1)  # (n, T)
            out[k : k + batch, gi] = torch.einsum("nt,nwt->nw", sq, s).sqrt().cpu().numpy()
    return out


def sensitivity_profile(
    model: nn.Module,
    x: Tensor,
    targets: Tensor,
    seg: Tensor,
    classes: list[str],
    quantiles: tuple[float, ...] = (0.5, 0.9, 0.99),
) -> pd.DataFrame:
    """Columns class, group, wave, mean, q50, q90, q99, max, n (records of that target class)."""
    s = cell_sensitivity(model, x, targets, seg)
    rows = []
    t = targets.cpu().numpy()
    for k, c in enumerate(classes):
        sel = s[t == k]
        if not len(sel):
            continue
        for gi, group in enumerate(GROUPS):
            for wi, wave in enumerate(WAVES):
                v = sel[:, gi, wi]
                rows.append(
                    {
                        "class": c,
                        "group": group,
                        "wave": wave,
                        "mean": v.mean(),
                        **{f"q{int(q * 100)}": np.quantile(v, q) for q in quantiles},
                        "max": v.max(),
                        "n": len(v),
                    }
                )
    return pd.DataFrame(rows)
