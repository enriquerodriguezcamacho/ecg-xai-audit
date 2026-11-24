"""Amplitude tracking (SPEC §9, P4.2): Spearman between |A| and the input amplitude per group,
X_limb(t) = ||(I, II)(t)||,
X_Vk(t) = |Vk(t)|; a high value means the map mostly mirrors the signal. Temporal maps (Grad-CAM) are compared at the
temporal marginal: |sum_g A_g(t)| against sum_g X_g(t)."""

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import Tensor

from ecgxai.leads import GROUPS, INDEPENDENT, to_independent

_PRECORDIAL_IDX = [INDEPENDENT.index(g) for g in GROUPS[1:]]


def amplitude_tracking(gt_map: Tensor, x: Tensor, temporal: bool = False) -> np.ndarray:
    """(N,) Spearman(|A|, |X_g|) over all (group, t) features; gt_map (N, 7, T), x (N, 12, T) mV.

    ``temporal``: Spearman(|sum_g A_g(t)|, sum_g X_g(t)) over t (Grad-CAM)."""
    x, gt_map = x.detach().cpu(), gt_map.detach().cpu()  # numpy statistics on CPU
    u = to_independent(x).double()
    limb = u[:, [INDEPENDENT.index("I"), INDEPENDENT.index("II")]].norm(dim=1, keepdim=True)
    amp = torch.cat([limb, u[:, _PRECORDIAL_IDX].abs()], dim=1)
    if temporal:
        a = gt_map.double().sum(1).abs().numpy()
        amp = amp.sum(1, keepdim=True)
    else:
        a = gt_map.double().abs().flatten(1).numpy()
    return np.array([spearmanr(ai, xi).statistic for ai, xi in zip(a, amp.flatten(1).numpy(), strict=True)])
