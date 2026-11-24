"""Group x window occlusion (Zeiler & Fergus 2014, adapted): each lead group is replaced by linear interpolation over a
20-sample window (stride 10) through ``ecgxai.perturb.replace_groups``; value = f(x) - f(x_occluded), averaged over the
windows covering each sample (SPEC §8.2)."""

import torch
from torch import Tensor, nn

from ecgxai.leads import GROUPS
from ecgxai.perturb import replace_groups
from ecgxai.xai.base import Explanation, XAIContext

WINDOW = 20
STRIDE = 10
BATCH = 128


def _starts(t: int) -> list[int]:
    s = list(range(0, t - WINDOW + 1, STRIDE))
    if s[-1] != t - WINDOW:
        s.append(t - WINDOW)
    return s


def occluded_inputs(x: Tensor, train_mean_mv: Tensor) -> tuple[Tensor, Tensor]:
    """All occluded copies of one record.

    Parameters
    ----------
    x : Tensor
        (12, T) mV.

    Returns
    -------
    xs : Tensor
        (K, 12, T), K = 7 groups x windows.
    cover : Tensor
        (K, 7, T) bool: the occluded (group, samples) of each copy.
    """
    t = x.shape[-1]
    masks = []
    for g in range(len(GROUPS)):
        for s in _starts(t):
            m = torch.zeros(len(GROUPS), t, dtype=torch.bool, device=x.device)
            m[g, s : s + WINDOW] = True
            masks.append(m)
    cover = torch.stack(masks)
    xs = replace_groups(x[None].expand(len(cover), -1, -1).contiguous(), cover, "interp", train_mean_mv=train_mean_mv)
    return xs, cover


@torch.no_grad()
def occlusion(model: nn.Module, x: Tensor, targets: Tensor, ctx: XAIContext) -> Explanation:
    model.eval()
    mu = torch.as_tensor(ctx.train_mean_mv, dtype=x.dtype, device=x.device)
    out = torch.zeros(len(x), len(GROUPS), x.shape[-1], device=x.device)
    for n in range(len(x)):
        xs, cover = occluded_inputs(x[n], mu)
        f0 = model(x[n : n + 1])[0, targets[n]]
        f = torch.cat([model(xs[k : k + BATCH])[:, targets[n]] for k in range(0, len(xs), BATCH)])
        delta = (f0 - f)[:, None, None] * cover
        out[n] = delta.sum(0) / cover.sum(0).clamp_min(1)
    return Explanation("occlusion", "contribution", out, out.float())
