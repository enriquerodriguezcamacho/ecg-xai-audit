"""Electrode-level noise (SPEC §2.3): noise is added to the 9 electrode potentials and mapped to the 12 leads, so the
limb identities (III = II - I, ...) hold for the noise itself. 50 Hz mains is at Nyquist for 100 Hz and is not
simulated.
"""

import math

import torch
from torch import Tensor

from ecgxai.leads import LEADS

ELECTRODES: tuple[str, ...] = ("RA", "LA", "LL", "C1", "C2", "C3", "C4", "C5", "C6")
FS = 100
WANDER_HZ = (0.05, 0.5)
EMG_HZ = (20.0, 45.0)
BURST_S = (0.2, 0.5)
BURST_FACTOR = 2.0  # burst std = BURST_FACTOR x emg_mv (not given in the SPEC; D-013)


def electrodes_to_leads(e: Tensor) -> Tensor:
    """Map electrode potentials to the 12 standard leads.

    Parameters
    ----------
    e : Tensor
        (..., 9, T) in ``ELECTRODES`` order (mV).

    Returns
    -------
    Tensor
        (..., 12, T) in ``LEADS`` order: I = LA-RA, II = LL-RA, III = LL-LA, aVR = RA-(LA+LL)/2, aVL = LA-(RA+LL)/2,
        aVF = LL-(RA+LA)/2, Vi = Ci - (RA+LA+LL)/3.
    """
    E = {name: e[..., k, :] for k, name in enumerate(ELECTRODES)}
    wct = (E["RA"] + E["LA"] + E["LL"]) / 3
    by = {
        "I": E["LA"] - E["RA"],
        "II": E["LL"] - E["RA"],
        "III": E["LL"] - E["LA"],
        "aVR": E["RA"] - (E["LA"] + E["LL"]) / 2,
        "aVL": E["LA"] - (E["RA"] + E["LL"]) / 2,
        "aVF": E["LL"] - (E["RA"] + E["LA"]) / 2,
    }
    by |= {f"V{i}": E[f"C{i}"] - wct for i in range(1, 7)}
    return torch.stack([by[lead] for lead in LEADS], dim=-2)


def _uniform(lo: float, hi: float, shape, g: torch.Generator | None) -> Tensor:
    return lo + (hi - lo) * torch.rand(shape, generator=g, dtype=torch.float64)


def _band_noise(shape: tuple[int, ...], band: tuple[float, float], std: float, g: torch.Generator | None) -> Tensor:
    """Gaussian noise band-limited by an FFT mask, rescaled to ``std`` per channel."""
    t = shape[-1]
    w = torch.randn(shape, generator=g, dtype=torch.float64)
    spec = torch.fft.rfft(w, dim=-1)
    f = torch.fft.rfftfreq(t, d=1 / FS, dtype=torch.float64)
    spec[..., (f < band[0]) | (f > band[1])] = 0
    n = torch.fft.irfft(spec, n=t, dim=-1)
    return n / n.std(dim=-1, keepdim=True).clamp_min(1e-12) * std


class ElectrodeNoise:
    """Training augmentation: wander + EMG (+ occasional burst) on the electrodes, mapped to the leads.

    Parameters
    ----------
    p : float
        Probability of adding noise to a record.
    wander_mv : float
        Amplitude of each of the 3 baseline-wander sinusoids (0.05-0.5 Hz, random phase) per electrode.
    emg_mv : float
        Std of the EMG component (Gaussian, band-limited to 20-45 Hz) per electrode.
    burst_p : float
        Probability of one 0.2-0.5 s Gaussian burst (std ``BURST_FACTOR * emg_mv``) on one random electrode.
    seed : int | None
        Seed of a private generator; None uses the global torch RNG (seeded per worker).
    """

    def __init__(
        self,
        p: float = 0.5,
        wander_mv: float = 0.3,
        emg_mv: float = 0.05,
        burst_p: float = 0.1,
        seed: int | None = None,
    ) -> None:
        self.p, self.wander_mv, self.emg_mv, self.burst_p = p, wander_mv, emg_mv, burst_p
        self.g = None if seed is None else torch.Generator().manual_seed(seed)

    def electrode_noise(self, t: int) -> Tensor:
        """(9, t) float64 electrode noise in mV."""
        g = self.g
        n = len(ELECTRODES)
        time = torch.arange(t, dtype=torch.float64) / FS
        freq = _uniform(*WANDER_HZ, (n, 3, 1), g)
        phase = _uniform(0, 2 * math.pi, (n, 3, 1), g)
        e = self.wander_mv * torch.sin(2 * math.pi * freq * time + phase).sum(dim=1)
        if self.emg_mv > 0:
            e = e + _band_noise((n, t), EMG_HZ, self.emg_mv, g)
        if self.burst_p > 0 and torch.rand((), generator=g) < self.burst_p:
            length = int(_uniform(*BURST_S, (), g) * FS)
            start = int(torch.randint(0, max(t - length, 1), (), generator=g))
            k = int(torch.randint(0, n, (), generator=g))
            e[k, start : start + length] += (
                BURST_FACTOR * self.emg_mv * torch.randn(min(length, t - start), generator=g, dtype=torch.float64)
            )
        return e

    def __call__(self, x: Tensor) -> Tensor:
        """x (12, T) mV -> (12, T) with noise added (unchanged with probability 1 - p)."""
        if torch.rand((), generator=self.g) >= self.p:
            return x
        return x + electrodes_to_leads(self.electrode_noise(x.shape[-1])).to(x.dtype)


def gaussian_electrode_noise(shape: tuple[int, int, int], sigma_mv: float, generator: torch.Generator) -> Tensor:
    """White Gaussian electrode noise (N, 9, T) with std ``sigma_mv`` (robustness metrics; map with
    ``electrodes_to_leads``)."""
    return sigma_mv * torch.randn(shape, generator=generator)
