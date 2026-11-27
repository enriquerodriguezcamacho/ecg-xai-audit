"""Robustness of explanations under physically consistent noise (SPEC §9, PREREGISTRATION P4.1).

For every record, ``n`` perturbed copies x' = x + electrodes_to_leads(noise) are drawn with i.i.d. Gaussian electrode
noise scaled so the lead-I noise std is ``noise_frac`` x the median lead-I std of train (so the limb identities hold by
construction). Only copies that keep the predicted label set (per-class thresholds chosen on val_a) are used.
- local Lipschitz estimate (LLE, Alvarez-Melis & Jaakkola 2018): max over kept copies of ||A(x) - A(x')||_2 /
  ||x - x'||_2;
- average sensitivity (Yeh et al. 2019, normalised as in SPEC §9): mean over kept copies of ||A(x) - A(x')||_2 /
  ||A(x)||_2.
Norms are taken on the (7, T) group-time map (the temporal marginal for Grad-CAM-1D, SPEC §9). Noise is drawn per
(seed, ecg_id, copy) with CPU generators, so a record's noise does not depend on its batch, position or device.
Per-sample arrays only; the P4.1 verdict ("robust" if the median average sensitivity < 0.5) is computed separately.
"""

import warnings

import numpy as np
import torch

from ecgxai.xai.smoothgrad import electrode_noise_like


def _gen(seed: int, ecg_id: int, copy: int) -> torch.Generator:
    return torch.Generator().manual_seed(
        int(np.random.SeedSequence([seed, int(ecg_id), copy, 41]).generate_state(1)[0])
    )


def _flat(a: torch.Tensor, temporal: bool) -> torch.Tensor:
    """(N, 7, T) -> (N, D) float64, the temporal marginal for temporal methods."""
    a = a.detach().double()
    return a.sum(1) if temporal else a.reshape(len(a), -1)


@torch.no_grad()
def _labels(model: torch.nn.Module, x: torch.Tensor, thr: np.ndarray) -> np.ndarray:
    model.eval()
    return torch.sigmoid(model(x)).cpu().numpy() >= thr[None, :]


def robustness(
    model: torch.nn.Module,
    explainer,
    x: torch.Tensor,
    targets: torch.Tensor,
    ctx,
    thr: np.ndarray,
    lead1_noise_std_mv: float,
    n: int = 20,
    seed: int = 0,
    temporal: bool = False,
) -> dict[str, np.ndarray]:
    """Per-sample LLE and average sensitivity of ``explainer`` on ``x``.

    Parameters
    ----------
    x : (N, 12, T) mV records; targets (N,) explained class indices; ctx the XAIContext of the same records.
    thr : (C,) per-class thresholds chosen on val_a (the "same predicted label set" rule).
    lead1_noise_std_mv : float
        Lead-I noise std (noise_frac x median train lead-I std).

    Returns
    -------
    dict with lle (N,), avg_sensitivity (N,) (NaN where no copy keeps the label set) and n_kept (N,) int.
    """
    a0 = _flat(explainer(model, x, targets, ctx).group_time, temporal)
    lab0 = _labels(model, x, thr)
    a0_norm = a0.norm(dim=1).cpu().numpy()
    ratios_lle = np.full((len(x), n), np.nan)
    ratios_sens = np.full((len(x), n), np.nan)
    for j in range(n):
        noise = torch.cat(
            [electrode_noise_like(x[i : i + 1], lead1_noise_std_mv, _gen(seed, ctx.ids[i], j)) for i in range(len(x))]
        ).to(x.device)
        xp = x + noise
        keep = (_labels(model, xp, thr) == lab0).all(axis=1)
        if not keep.any():
            continue
        ap = _flat(explainer(model, xp, targets, ctx).group_time, temporal)
        d = (a0 - ap).norm(dim=1).cpu().numpy()
        dx = noise.double().reshape(len(x), -1).norm(dim=1).cpu().numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            ratios_lle[keep, j] = (d / dx)[keep]
            ratios_sens[keep, j] = (d / np.where(a0_norm > 0, a0_norm, np.nan))[keep]
    n_kept = np.isfinite(ratios_lle).sum(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # rows without a kept copy are NaN by design
        lle = np.where(n_kept > 0, np.nanmax(np.where(np.isfinite(ratios_lle), ratios_lle, -np.inf), axis=1), np.nan)
        sens = np.where(n_kept > 0, np.nanmean(ratios_sens, axis=1), np.nan)
    return {"lle": lle, "avg_sensitivity": sens, "n_kept": n_kept}


def p41_verdict(avg_sensitivity: np.ndarray, robust_median_below: float) -> str:
    """P4.1: "robust" if the median average sensitivity is below the threshold; "not evaluable" with no kept copy."""
    v = np.asarray(avg_sensitivity, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return "not evaluable"
    return "robust" if float(np.median(v)) < robust_median_below else "not robust"


__all__ = ["robustness", "p41_verdict"]
