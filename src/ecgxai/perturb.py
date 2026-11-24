"""Every replacement / occlusion / removal of ECG content (SPEC §3; D-002).

Edits are made on the 8 independent leads (I, II, V1-V6) and propagated to III, aVR, aVL, aVF with
``ecgxai.leads.propagate_delta`` (Wagner et al. 2024, arXiv 2305.17043), so no perturbation creates a physically
impossible 12-lead ECG and unmasked samples stay bit-identical.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from ecgxai.data.splits import TRAIN_FOLDS
from ecgxai.leads import GROUPS, INDEPENDENT, LEADS, propagate_delta, to_independent

Strategy = Literal["zero", "mean", "interp", "infill"]
STRATEGIES: tuple[str, ...] = ("zero", "mean", "interp", "infill")
_IDX_INDEPENDENT = [LEADS.index(lead) for lead in INDEPENDENT]


def _interp(u: Tensor, mask: Tensor, fill: Tensor) -> Tensor:
    """Linear interpolation in time across masked runs (constant at the edges; ``fill`` if all masked)."""
    un, mn = u.detach().cpu().double().numpy(), mask.cpu().numpy()
    out = un.copy()
    t = np.arange(un.shape[-1])
    for n, c in zip(*np.nonzero(mn.any(axis=-1)), strict=True):
        keep = ~mn[n, c]
        out[n, c, mn[n, c]] = np.interp(t[mn[n, c]], t[keep], un[n, c, keep]) if keep.any() else float(fill[c])
    return torch.from_numpy(out).to(u.dtype).to(u.device)


def replace_u(
    x: Tensor, mask_u: Tensor, strategy: Strategy, *, train_mean_mv: Tensor, donor: Tensor | None = None
) -> Tensor:
    """Replace masked samples of the independent leads and propagate the change.

    Parameters
    ----------
    x : Tensor
        (N, 12, T) mV, ``LEADS`` order.
    mask_u : Tensor
        (N, 8, T) bool over ``INDEPENDENT``; True = replace.
    strategy : {"zero", "mean", "interp", "infill"}
        zero: 0 mV; mean: per-lead train mean (``Normalizer.mu``); interp: linear interpolation in time between the
        unmasked samples bordering each masked run (constant at the record edges, train mean if fully masked);
        infill: the same samples of ``donor``.
    train_mean_mv : Tensor
        (12,) per-lead train mean in mV (``LEADS`` order).
    donor : Tensor | None
        (N, 12, T) donor ECGs (``DonorBank.donors``), required for ``infill``.

    Returns
    -------
    Tensor
        (N, 12, T), dtype of ``x``; limb residuals of ``x`` preserved, unmasked samples bit-identical.
    """
    u = to_independent(x)
    mask_u = mask_u.to(device=x.device, dtype=torch.bool)
    mean_u = torch.as_tensor(train_mean_mv, dtype=x.dtype, device=x.device)[_IDX_INDEPENDENT]
    if strategy == "zero":
        target = torch.zeros_like(u)
    elif strategy == "mean":
        target = mean_u[None, :, None].expand_as(u)
    elif strategy == "interp":
        target = _interp(u, mask_u, mean_u.cpu())
    elif strategy == "infill":
        if donor is None:
            raise ValueError("infill needs donor ECGs (DonorBank.donors)")
        target = to_independent(donor.to(x.dtype))
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    du = torch.where(mask_u, target - u, torch.zeros_like(u))
    return propagate_delta(x, du)


def permute_u(x: Tensor, idx: list[int], perm: Tensor) -> Tensor:
    """Permute whole independent leads across records (grouped PFI) and propagate the change to the derived leads.

    Parameters
    ----------
    x : Tensor
        (N, 12, T) mV, ``LEADS`` order.
    idx : list[int]
        Positions in ``INDEPENDENT`` to permute together (limb group: I and II with the same permutation).
    perm : Tensor
        (N,) permutation of the records.

    Returns
    -------
    Tensor
        (N, 12, T): record n takes leads ``idx`` of record ``perm[n]``; other independent leads are bit-identical and
        III, aVR, aVL, aVF follow through ``propagate_delta``.
    """
    u = to_independent(x)
    du = torch.zeros_like(u)
    du[:, idx] = u[perm][:, idx] - u[:, idx]
    return propagate_delta(x, du)


def group_mask_to_independent(mask_g: Tensor) -> Tensor:
    """(N, 7, T) group mask -> (N, 8, T) mask over ``INDEPENDENT`` (limb -> I and II together)."""
    by_lead = {"I": mask_g[:, GROUPS.index("limb")], "II": mask_g[:, GROUPS.index("limb")]}
    by_lead |= {g: mask_g[:, GROUPS.index(g)] for g in GROUPS[1:]}
    return torch.stack([by_lead[lead] for lead in INDEPENDENT], dim=1)


def replace_groups(x: Tensor, mask_g: Tensor, strategy: Strategy, **kw) -> Tensor:
    """``replace_u`` with a (N, 7, T) mask over ``GROUPS`` (the limb group edits I and II together)."""
    return replace_u(x, group_mask_to_independent(mask_g), strategy, **kw)


@dataclass
class DonorBank:
    """NORM-only train records used as infill donors.

    Attributes
    ----------
    ids : np.ndarray
        (D,) donor ecg_ids.
    rows : np.ndarray
        (D,) rows in the signal cache.
    median_rr : np.ndarray
        (D,) median RR interval in samples (100 Hz).
    first_r : np.ndarray
        (D,) first R peak (100 Hz sample).
    signals : np.ndarray
        Cache array (N_all, 12, T) mV (memmap).
    seed : int
        Tie-breaking seed.
    """

    ids: np.ndarray
    rows: np.ndarray
    median_rr: np.ndarray
    first_r: np.ndarray
    signals: np.ndarray
    seed: int = 0

    def donors(self, median_rr: np.ndarray, first_r: np.ndarray, exclude_ids: np.ndarray | None = None) -> Tensor:
        """Donor ECG for each record: closest median RR, rolled so that the first R peaks coincide.

        A record with fewer than two R peaks (median RR NaN) is matched to the bank's median RR.

        Parameters
        ----------
        median_rr, first_r : np.ndarray
            (N,) of the records to perturb (100 Hz samples).
        exclude_ids : np.ndarray | None
            (N,) ecg_ids of those records; a record is never its own donor.

        Returns
        -------
        Tensor
            (N, 12, T) float32 mV. Deterministic given ``seed`` (ties broken by a seeded permutation).
        """
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(self.ids))  # fixed tie-breaking order
        out = []
        fallback_rr = float(np.median(self.median_rr))
        for k in range(len(median_rr)):
            rr_k = float(median_rr[k]) if np.isfinite(median_rr[k]) else fallback_rr  # < 2 R peaks (D-013)
            dist = np.abs(self.median_rr[order] - rr_k).astype(float)
            if exclude_ids is not None:
                dist[self.ids[order] == exclude_ids[k]] = np.inf
            j = order[int(np.argmin(dist))]
            sig = np.asarray(self.signals[self.rows[j]], dtype=np.float32)
            out.append(np.roll(sig, int(first_r[k]) - int(self.first_r[j]), axis=-1))
        return torch.from_numpy(np.stack(out))


def rr_features(rpeaks: np.ndarray) -> tuple[float, int]:
    """(median RR in samples, first R peak) of one record; RR = NaN with fewer than two peaks."""
    r = np.asarray(rpeaks, dtype=np.int64)
    if len(r) == 0:
        return float("nan"), 0
    return (float(np.median(np.diff(r))) if len(r) > 1 else float("nan")), int(r[0])


def donor_bank(
    split_ids: np.ndarray, meta: pd.DataFrame, segments: dict, signals: np.ndarray | None = None, seed: int = 0
) -> DonorBank:
    """Build the infill donor bank from the NORM-only records among ``split_ids`` (pass the train ids).

    Parameters
    ----------
    split_ids : np.ndarray
        ecg_ids the bank may draw from (train only, by the leakage rules).
    meta : pd.DataFrame
        Cache metadata (y_<superclass> columns, ``row``).
    segments : dict
        ``load_segments()`` output (``rpeaks`` per row).
    signals : np.ndarray | None
        Cache signals (memmap); loaded from data/processed when None.
    seed : int
        Tie-breaking seed.
    """
    if signals is None:
        from ecgxai.data.cache import load_signals

        signals = load_signals()
    m = meta.loc[np.asarray(split_ids)]
    if not m["strat_fold"].isin(TRAIN_FOLDS).all():
        raise ValueError("donor_bank accepts train ids only (folds 1-8; .claude/rules/data-leakage.md)")
    others = [c for c in ("y_MI", "y_STTC", "y_CD", "y_HYP")]
    m = m[m["y_NORM"] & ~m[others].any(axis=1)]
    feats = [rr_features(segments["rpeaks"][r]) for r in m["row"]]
    rr = np.array([f[0] for f in feats])
    ok = np.isfinite(rr)
    return DonorBank(
        ids=m.index.to_numpy()[ok],
        rows=m["row"].to_numpy()[ok],
        median_rr=rr[ok],
        first_r=np.array([f[1] for f in feats])[ok],
        signals=signals,
        seed=seed,
    )
