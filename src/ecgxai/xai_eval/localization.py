"""Localisation against clinical lead-group x wave masks (SPEC §9, PREREGISTRATION P6, docs/CLINICAL_MASKS.md).

Relevance mass / rank follow Arras et al. 2022 (CLEVR-XAI, "relevance mass accuracy" and "relevance rank accuracy");
the coverage ratio normalises the mass by the mask's share of the (7, T) map, so 1 = no better than a uniform map.
Masks come from the hook-frozen configs/clinical_masks.yaml; waves from data/processed/segments.npz (WAVES) and its
QRS sub-windows (SUBWINDOWS). Relevance: contribution maps use A+ (positive part), sensitivity maps |A|; temporal maps
(Grad-CAM: one map repeated over the 7 groups) are scored at the temporal marginal against the time support of the
mask, as for every other cross-method comparison (SPEC §9). Every metric returns a per-sample (N,) array.
"""

from pathlib import Path
from typing import Literal

import numpy as np
import torch
import yaml
from torch import Tensor

from ecgxai.data import REPO_ROOT
from ecgxai.data.segments import SUBWINDOWS, WAVES
from ecgxai.leads import GROUPS

MASKS_PATH = REPO_ROOT / "configs" / "clinical_masks.yaml"
Kind = Literal["contribution", "sensitivity", "temporal"]


def load_mask_config(path: Path = MASKS_PATH) -> dict:
    """Parsed configs/clinical_masks.yaml; checks group order and wave names."""
    cfg = yaml.safe_load(Path(path).read_text())
    if tuple(cfg["groups"]) != GROUPS:
        raise ValueError(f"mask groups {cfg['groups']} != ecgxai.leads.GROUPS {GROUPS}")
    for name, m in cfg["masks"].items():
        for cell in m["cells"]:
            bad_g = set(cell["groups"]) - set(GROUPS)
            bad_w = set(cell["waves"]) - set(WAVES) - set(SUBWINDOWS)
            if bad_g or bad_w:
                raise ValueError(f"{name}: unknown groups {bad_g} or waves {bad_w}")
    return cfg


def clinical_mask(subclass: str, seg: Tensor, sub: Tensor, cfg: dict) -> Tensor:
    """(N, 7, T) bool mask of ``subclass``: union over its cells of (cell groups) x (union of cell waves).

    Parameters
    ----------
    subclass : str
        Key of ``cfg["masks"]`` (probe class name, e.g. "LAFB"; D-016).
    seg : Tensor
        (N, 6, T) bool wave masks in ``WAVES`` order.
    sub : Tensor
        (N, 3, T) bool QRS sub-windows in ``SUBWINDOWS`` order.
    cfg : dict
        ``load_mask_config()``.
    """
    if subclass not in cfg["masks"]:
        raise KeyError(f"no clinical mask for {subclass!r}")
    n, _, t = seg.shape
    mask = torch.zeros(n, len(GROUPS), t, dtype=torch.bool)
    for cell in cfg["masks"][subclass]["cells"]:
        wave = torch.zeros(n, t, dtype=torch.bool)
        for w in cell["waves"]:
            wave |= seg[:, WAVES.index(w)].bool() if w in WAVES else sub[:, SUBWINDOWS.index(w)].bool()
        for g in cell["groups"]:
            mask[:, GROUPS.index(g)] |= wave
    return mask


def _relevance_and_mask(a: Tensor, mask: Tensor, kind: Kind) -> tuple[np.ndarray, np.ndarray]:
    """Flattened (N, F) non-negative relevance and bool mask at the level the method is scored at."""
    a, mask = a.detach().cpu().double(), mask.cpu()
    if kind == "temporal":
        r, m = a.sum(1).abs(), mask.any(1)
    elif kind == "sensitivity":
        r, m = a.abs(), mask
    elif kind == "contribution":
        r, m = a.clamp(min=0), mask
    else:
        raise ValueError(kind)
    return r.flatten(1).numpy(), m.flatten(1).numpy()


def relevance_mass(a: Tensor, mask: Tensor, kind: Kind = "contribution") -> np.ndarray:
    """(N,) share of relevance inside the mask; NaN when the record has no relevance (all A+ zero)."""
    r, m = _relevance_and_mask(a, mask, kind)
    tot = r.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, (r * m).sum(1) / tot, np.nan)


def relevance_rank(a: Tensor, mask: Tensor, kind: Kind = "contribution") -> np.ndarray:
    """(N,) |top-K(relevance) ∩ mask| / K with K = |mask| (ties broken by position); NaN for an empty mask."""
    r, m = _relevance_and_mask(a, mask, kind)
    out = np.full(len(r), np.nan)
    for i, (ri, mi) in enumerate(zip(r, m, strict=True)):
        k = int(mi.sum())
        if k == 0 or not (ri > 0).any():
            continue
        top = np.argsort(-ri, kind="stable")[:k]
        out[i] = mi[top].sum() / k
    return out


def coverage_ratio(a: Tensor, mask: Tensor, kind: Kind = "contribution") -> np.ndarray:
    """(N,) relevance_mass / (|mask| / F) with F = 7 T (T for temporal maps); > 1 = more mass than a uniform map."""
    r, m = _relevance_and_mask(a, mask, kind)
    share = m.sum(1) / m.shape[1]
    mass = relevance_mass(a, mask, kind)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(share > 0, mass / share, np.nan)


__all__ = ["MASKS_PATH", "load_mask_config", "clinical_mask", "relevance_mass", "relevance_rank", "coverage_ratio"]
