"""Single source of truth for lead order, lead groups and derived limb leads (SPEC §3).

The limb leads III, aVR, aVL and aVF are linear combinations of I and II:
III = II - I, aVR = -(I + II) / 2, aVL = I - II / 2, aVF = II - I / 2.
"""

import numpy as np
import torch
from torch import Tensor

LEADS: tuple[str, ...] = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
LIMB: tuple[str, ...] = LEADS[:6]
INDEPENDENT: tuple[str, ...] = ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")
DERIVED: tuple[str, ...] = tuple(lead for lead in LIMB if lead not in INDEPENDENT)


def derive_limb(i: Tensor, ii: Tensor) -> Tensor:
    """Build the six limb leads from leads I and II.

    Parameters
    ----------
    i, ii : Tensor
        Leads I and II, shape (..., T), any floating dtype (same for both).

    Returns
    -------
    Tensor
        Shape (..., 6, T) in ``LIMB`` order (I, II, III, aVR, aVL, aVF); dtype of the inputs.
    """
    by_name = {
        "I": i,
        "II": ii,
        "III": ii - i,
        "aVR": -(i + ii) / 2,
        "aVL": i - ii / 2,
        "aVF": ii - i / 2,
    }
    return torch.stack([by_name[lead] for lead in LIMB], dim=-2)


def limb_residual_uv(x: np.ndarray) -> dict[str, np.ndarray]:
    """Per-record RMS of each derived limb lead minus its value implied by I and II.

    Parameters
    ----------
    x : np.ndarray
        ECGs of shape (N, 12, T) in mV, lead order ``LEADS``.

    Returns
    -------
    dict[str, np.ndarray]
        Keys ``DERIVED`` (III, aVR, aVL, aVF); each value has shape (N,), RMS over time in µV (float64).
    """
    x64 = np.asarray(x, dtype=np.float64)
    derived = derive_limb(
        torch.from_numpy(x64[:, LEADS.index("I")]), torch.from_numpy(x64[:, LEADS.index("II")])
    ).numpy()
    out: dict[str, np.ndarray] = {}
    for lead in DERIVED:
        res_mv = x64[:, LEADS.index(lead)] - derived[:, LIMB.index(lead)]
        out[lead] = np.sqrt(np.mean(res_mv**2, axis=-1)) * 1000.0
    return out


GROUPS: tuple[str, ...] = ("limb", "V1", "V2", "V3", "V4", "V5", "V6")  # the 7 lead groups used for all comparisons
TERRITORIES: dict[str, tuple[str, ...]] = {
    "limb": LIMB,
    "septal": ("V1", "V2"),
    "anterior": ("V3", "V4"),
    "lateral": ("V5", "V6"),
}
_IDX_INDEPENDENT = [LEADS.index(lead) for lead in INDEPENDENT]
_PRECORDIAL = tuple(lead for lead in INDEPENDENT if lead not in LIMB)


def to_independent(x: Tensor) -> Tensor:
    """Select the independent leads.

    Parameters
    ----------
    x : Tensor
        (..., 12, T) in ``LEADS`` order.

    Returns
    -------
    Tensor
        (..., 8, T) in ``INDEPENDENT`` order.
    """
    return x[..., _IDX_INDEPENDENT, :]


def from_independent(u: Tensor) -> Tensor:
    """Rebuild 12 leads from the independent ones, regenerating III, aVR, aVL, aVF.

    Parameters
    ----------
    u : Tensor
        (..., 8, T) in ``INDEPENDENT`` order.

    Returns
    -------
    Tensor
        (..., 12, T) in ``LEADS`` order.
    """
    limb = derive_limb(u[..., INDEPENDENT.index("I"), :], u[..., INDEPENDENT.index("II"), :])
    by_name = {lead: limb[..., k, :] for k, lead in enumerate(LIMB)}
    by_name |= {lead: u[..., INDEPENDENT.index(lead), :] for lead in _PRECORDIAL}
    return torch.stack([by_name[lead] for lead in LEADS], dim=-2)


def propagate_delta(x: Tensor, du: Tensor) -> Tensor:
    """Apply a change of the independent leads to a 12-lead ECG and propagate it to the derived leads.

    Parameters
    ----------
    x : Tensor
        (..., 12, T) mV; its limb identities need not hold exactly (residuals are preserved).
    du : Tensor
        (..., 8, T) change of the independent leads.

    Returns
    -------
    Tensor
        (..., 12, T) = x + from_independent(du); samples where the propagated change is zero are returned
        bit-identical to ``x``.
    """
    d = from_independent(du.to(x.dtype))
    return torch.where(d != 0, x + d, x)


def independent_grad(g: Tensor) -> Tensor:
    """Gradient with respect to the independent leads by the chain rule through ``from_independent``.

    Parameters
    ----------
    g : Tensor
        (..., 12, T) gradient of f with respect to the 12 leads.

    Returns
    -------
    Tensor
        (..., 8, T) = d f(from_independent(u)) / du in ``INDEPENDENT`` order.
    """
    G = {lead: g[..., LEADS.index(lead), :] for lead in LEADS}
    out = {
        "I": G["I"] - G["III"] - 0.5 * G["aVR"] + G["aVL"] - 0.5 * G["aVF"],
        "II": G["II"] + G["III"] - 0.5 * G["aVR"] - 0.5 * G["aVL"] + G["aVF"],
    }
    out |= {lead: G[lead] for lead in _PRECORDIAL}
    return torch.stack([out[lead] for lead in INDEPENDENT], dim=-2)


def aggregate_groups(a: Tensor, kind: str) -> Tensor:
    """Aggregate a 12-lead attribution to the 7 lead groups.

    Parameters
    ----------
    a : Tensor
        (N, 12, T) attribution (contribution methods) or the SIGNED gradient with respect to the 12 leads
        (sensitivity methods; e.g. captum ``Saliency(...).attribute(..., abs=False)``): the chain rule in
        ``independent_grad`` is wrong on absolute values.
    kind : {"contribution", "sensitivity"}
        contribution (IxG, IG, TIMING, LRP): signed sum over the leads of each group;
        sensitivity (Saliency, SmoothGrad): L2 norm of ``independent_grad`` over each group's independent leads
        (limb: I and II).

    Returns
    -------
    Tensor
        (N, 7, T) in ``GROUPS`` order.
    """
    if kind == "contribution":
        limb = a[..., [LEADS.index(lead) for lead in LIMB], :].sum(dim=-2, keepdim=True)
        prec = a[..., [LEADS.index(lead) for lead in GROUPS[1:]], :]
        return torch.cat([limb, prec], dim=-2)
    if kind == "sensitivity":
        ig = independent_grad(a)
        limb = ig[..., [INDEPENDENT.index("I"), INDEPENDENT.index("II")], :].norm(dim=-2, keepdim=True)
        prec = ig[..., [INDEPENDENT.index(lead) for lead in GROUPS[1:]], :].abs()
        return torch.cat([limb, prec], dim=-2)
    raise ValueError(f"unknown kind {kind!r} (temporal maps have no lead axis)")


def group_segment(a_gt: Tensor, seg: Tensor) -> Tensor:
    """Sum a group-time map within each wave segment.

    Parameters
    ----------
    a_gt : Tensor
        (N, 7, T) group-time map.
    seg : Tensor
        (N, 6, T) bool wave masks (``ecgxai.data.segments.WAVES``).

    Returns
    -------
    Tensor
        (N, 7, 6) sums.
    """
    return torch.einsum("ngt,nwt->ngw", a_gt, seg.to(a_gt.dtype))
