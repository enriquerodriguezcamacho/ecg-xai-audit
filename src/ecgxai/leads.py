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
