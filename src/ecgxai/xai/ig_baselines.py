"""Integrated Gradients (Sundararajan et al. 2017) with three physically consistent baselines (SPEC §8.2).

Every baseline is built on the 8 independent leads and expanded with ``from_independent``, so it satisfies the limb
identities exactly (asserted in tests).
"""

import numpy as np
import torch
from captum.attr import IntegratedGradients
from scipy.signal import butter, sosfiltfilt
from torch import Tensor, nn

from ecgxai.leads import INDEPENDENT, aggregate_groups, from_independent, to_independent
from ecgxai.xai.base import Explanation, XAIContext, target_logits

FS = 100
LOWPASS_HZ = 0.5
LOWPASS_ORDER = 2
N_STEPS = 64
N_STEPS_RETRY = 128
DELTA_TOL = 0.01  # relative to abs(f(x) - f(b))
INTERNAL_BATCH = 64


def zero_baseline(x: Tensor, ctx: XAIContext | None = None) -> Tensor:
    """0 mV on every lead."""
    return torch.zeros_like(x)


def lowpass_baseline(x: Tensor, ctx: XAIContext | None = None) -> Tensor:
    """x low-pass filtered at 0.5 Hz (zero-phase Butterworth) on the independent leads, derived leads regenerated."""
    sos = butter(LOWPASS_ORDER, LOWPASS_HZ, btype="low", fs=FS, output="sos")
    u = sosfiltfilt(sos, to_independent(x).detach().cpu().double().numpy(), axis=-1)  # scipy filter on CPU
    return from_independent(torch.from_numpy(u.copy())).to(device=x.device, dtype=x.dtype)


def normbeat_baseline(x: Tensor, ctx: XAIContext) -> Tensor:
    """Median NORM-only train beat (independent leads) placed at the R peaks of each record; 0 mV elsewhere."""
    tpl = torch.as_tensor(ctx.normbeat_template, dtype=x.dtype, device=x.device)
    length, off = tpl.shape[-1], ctx.normbeat_offset
    u = torch.zeros(x.shape[0], len(INDEPENDENT), x.shape[-1], dtype=x.dtype, device=x.device)
    for n, rp in enumerate(ctx.rpeaks):
        for r in np.asarray(rp, dtype=int):
            a, b = r - off, r - off + length
            lo, hi = max(a, 0), min(b, x.shape[-1])
            if hi > lo:
                u[n, :, lo:hi] = tpl[:, lo - a : hi - a]
    return from_independent(u)


BASELINES = {"zero": zero_baseline, "lowpass": lowpass_baseline, "normbeat": normbeat_baseline}


def _ig(model: nn.Module, x: Tensor, b: Tensor, targets: Tensor, n_steps: int) -> tuple[Tensor, Tensor]:
    ig = IntegratedGradients(model, multiply_by_inputs=True)
    a, d = ig.attribute(
        x,
        baselines=b,
        target=targets,
        n_steps=n_steps,
        method="gausslegendre",
        internal_batch_size=INTERNAL_BATCH,
        return_convergence_delta=True,
    )
    return a.detach(), d.detach()


def make_ig(baseline: str):
    """IG explainer for one baseline; samples with abs(delta) > 0.01 abs(f(x) - f(b)) are recomputed with 128 steps."""

    def explain(model: nn.Module, x: Tensor, targets: Tensor, ctx: XAIContext | None = None) -> Explanation:
        model.eval()
        b = BASELINES[baseline](x, ctx)
        a, delta = _ig(model, x, b, targets, N_STEPS)
        with torch.no_grad():
            gap = (target_logits(model, x, targets) - target_logits(model, b, targets)).abs()
        steps = torch.full((len(x),), N_STEPS, device=x.device)
        bad = delta.abs() > DELTA_TOL * gap
        if bad.any():
            a2, d2 = _ig(model, x[bad], b[bad], targets[bad], N_STEPS_RETRY)
            a[bad], delta[bad], steps[bad] = a2, d2, N_STEPS_RETRY
        extra = {
            k: v.detach().cpu().numpy() for k, v in (("convergence_delta", delta), ("abs_gap", gap), ("n_steps", steps))
        }
        return Explanation(f"ig_{baseline}", "contribution", a, aggregate_groups(a, "contribution").float(), extra)

    return explain


def norm_beat_template(
    signals: np.ndarray, rows: np.ndarray, rpeaks: np.ndarray, offset: int, length: int
) -> np.ndarray:
    """(8, length) median beat on the independent leads over all complete beats of ``rows`` (NORM-only train rows).

    Parameters
    ----------
    signals : np.ndarray
        Cache (N_all, 12, T) mV.
    rows : np.ndarray
        Cache rows to use (train NORM-only records only).
    rpeaks : np.ndarray
        Object array of R peaks per cache row (segments.npz).
    """
    beats = []
    for r in rows:
        u = to_independent(torch.from_numpy(np.asarray(signals[r], dtype=np.float32))).numpy()
        for p in np.asarray(rpeaks[r], dtype=int):
            if p - offset >= 0 and p - offset + length <= u.shape[-1]:
                beats.append(u[:, p - offset : p - offset + length])
    return np.median(np.stack(beats), axis=0).astype(np.float32)
