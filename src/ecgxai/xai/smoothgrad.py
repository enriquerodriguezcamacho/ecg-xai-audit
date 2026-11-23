"""SmoothGrad (Smilkov et al. 2017) with electrode-level noise so every noisy input is a physically consistent ECG."""

import math

import torch
from torch import Tensor, nn

from ecgxai.data.electrode_noise import electrodes_to_leads, gaussian_electrode_noise
from ecgxai.leads import aggregate_groups
from ecgxai.xai.base import Explanation, XAIContext

N_SAMPLES = 32


def electrode_noise_like(x: Tensor, lead1_std_mv: float, generator: torch.Generator) -> Tensor:
    """(N, 12, T) lead noise from i.i.d. electrode noise scaled so the lead-I noise std is ``lead1_std_mv``
    (lead I = LA - RA, so each electrode gets std / sqrt(2))."""
    e = gaussian_electrode_noise((x.shape[0], 9, x.shape[-1]), lead1_std_mv / math.sqrt(2), generator)
    return electrodes_to_leads(e).to(x.dtype)


def smoothgrad(model: nn.Module, x: Tensor, targets: Tensor, ctx: XAIContext) -> Explanation:
    """Mean signed gradient of the target logit over ``N_SAMPLES`` noisy copies (seed ``ctx.seed``)."""
    model.eval()
    g = torch.Generator().manual_seed(ctx.seed)
    acc = torch.zeros_like(x)
    idx = torch.arange(len(x))
    for _ in range(N_SAMPLES):
        xn = (x + electrode_noise_like(x, ctx.noise_lead1_std_mv, g)).requires_grad_(True)
        (grad,) = torch.autograd.grad(model(xn)[idx, targets].sum(), xn)
        acc += grad
    native = acc / N_SAMPLES
    return Explanation("smoothgrad", "sensitivity", native, aggregate_groups(native, "sensitivity").float())
