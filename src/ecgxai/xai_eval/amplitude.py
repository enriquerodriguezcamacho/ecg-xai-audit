"""Amplitude tracking (SPEC §9, P4.2): Spearman between |A| and the input amplitude per group,
X_limb(t) = ||(I, II)(t)||,
X_Vk(t) = |Vk(t)|; a high value means the map mostly mirrors the signal."""

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import Tensor

from ecgxai.leads import INDEPENDENT, to_independent


def amplitude_tracking(gt_map: Tensor, x: Tensor) -> np.ndarray:
    """(N,) Spearman(|A|, |X_g|) over all (group, t) features."""
    u = to_independent(x).double()
    limb = u[:, [INDEPENDENT.index("I"), INDEPENDENT.index("II")]].norm(dim=1, keepdim=True)
    amp = torch.cat([limb, u[:, 2:].abs()], dim=1)
    a = gt_map.double().abs().flatten(1).numpy()
    return np.array([spearmanr(ai, xi).statistic for ai, xi in zip(a, amp.flatten(1).numpy(), strict=True)])
