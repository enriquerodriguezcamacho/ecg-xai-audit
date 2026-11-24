"""SmoothGrad (Smilkov et al. 2017) with electrode-level noise so every noisy input is a physically consistent ECG."""

import math

import numpy as np
import torch
from torch import Tensor, nn

from ecgxai.data.electrode_noise import ELECTRODES, electrodes_to_leads, gaussian_electrode_noise
from ecgxai.leads import aggregate_groups
from ecgxai.xai.base import Explanation, XAIContext

N_SAMPLES = 32


def electrode_noise_like(x: Tensor, lead1_std_mv: float, generator: torch.Generator) -> Tensor:
    """(N, 12, T) lead noise from i.i.d. electrode noise scaled so the lead-I noise std is ``lead1_std_mv``
    (lead I = LA - RA, so each electrode gets std / sqrt(2))."""
    e = gaussian_electrode_noise((x.shape[0], len(ELECTRODES), x.shape[-1]), lead1_std_mv / math.sqrt(2), generator)
    return electrodes_to_leads(e).to(x.dtype)


def _record_generator(seed: int, ecg_id: int) -> torch.Generator:
    """Generator seeded per (seed, ecg_id): a record's noise does not depend on its batch or position."""
    return torch.Generator().manual_seed(int(np.random.SeedSequence([seed, int(ecg_id)]).generate_state(1)[0]))


def smoothgrad(model: nn.Module, x: Tensor, targets: Tensor, ctx: XAIContext) -> Explanation:
    """Mean signed gradient of the target logit over ``N_SAMPLES`` noisy copies; noise seeded per (ctx.seed, ecg_id)."""
    model.eval()
    gens = [_record_generator(ctx.seed, i) for i in ctx.ids]
    acc = torch.zeros_like(x)
    idx = torch.arange(len(x), device=x.device)
    for _ in range(N_SAMPLES):
        noise = torch.cat([electrode_noise_like(x[i : i + 1], ctx.noise_lead1_std_mv, g) for i, g in enumerate(gens)])
        noise = noise.to(x.device)  # drawn with CPU generators (same noise on CPU and GPU)
        xn = (x + noise).requires_grad_(True)
        (grad,) = torch.autograd.grad(model(xn)[idx, targets].sum(), xn)
        acc += grad
    native = acc / N_SAMPLES
    return Explanation("smoothgrad", "sensitivity", native, aggregate_groups(native, "sensitivity").float())
