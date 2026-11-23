"""Electrode-level noise keeps the limb identities (SPEC §2.3, M3 acceptance)."""

import numpy as np
import torch
from ecgxai.data.electrode_noise import (
    ELECTRODES,
    ElectrodeNoise,
    electrodes_to_leads,
    gaussian_electrode_noise,
)

from ecgxai.leads import LEADS, from_independent, limb_residual_uv, to_independent


def test_electrodes_to_leads_formulas() -> None:
    g = torch.Generator().manual_seed(0)
    e = torch.randn(3, 9, 50, generator=g, dtype=torch.float64)
    x = electrodes_to_leads(e)
    E = {name: e[:, k] for k, name in enumerate(ELECTRODES)}
    wct = (E["RA"] + E["LA"] + E["LL"]) / 3
    expected = {
        "I": E["LA"] - E["RA"],
        "II": E["LL"] - E["RA"],
        "III": E["LL"] - E["LA"],
        "aVR": E["RA"] - (E["LA"] + E["LL"]) / 2,
        "aVL": E["LA"] - (E["RA"] + E["LL"]) / 2,
        "aVF": E["LL"] - (E["RA"] + E["LA"]) / 2,
        **{f"V{i}": E[f"C{i}"] - wct for i in range(1, 7)},
    }
    for lead, v in expected.items():
        torch.testing.assert_close(x[:, LEADS.index(lead)], v, rtol=0, atol=1e-12)
    assert limb_residual_uv(x.numpy())["aVF"].max() < 1e-9


def test_augmentation_keeps_identities_and_changes_signal() -> None:
    g = torch.Generator().manual_seed(1)
    x = from_independent(torch.randn(8, T := 1000, generator=g).reshape(1, 8, T).repeat(4, 1, 1) * 0.3)
    aug = ElectrodeNoise(p=1.0, seed=0)
    y = torch.stack([aug(xi) for xi in x])
    assert y.shape == x.shape and y.dtype == x.dtype
    assert not torch.equal(y, x)
    res = limb_residual_uv(y.double().numpy())
    assert max(v.max() for v in res.values()) < 0.5  # µV, float32 rounding only
    noise = (y - x).double()
    assert 0.01 < noise.std() < 1.0  # mV scale of wander + EMG


def test_augmentation_p0_is_identity_and_seeded() -> None:
    x = torch.randn(12, 1000)
    assert torch.equal(ElectrodeNoise(p=0.0, seed=0)(x), x)
    a, b = ElectrodeNoise(p=1.0, seed=3)(x), ElectrodeNoise(p=1.0, seed=3)(x)
    assert torch.equal(a, b)


def test_emg_band() -> None:
    """EMG component is band-limited to 20-45 Hz (fs = 100 Hz)."""
    aug = ElectrodeNoise(p=1.0, wander_mv=0.0, emg_mv=0.05, burst_p=0.0, seed=0)
    d = aug(torch.zeros(12, 1000)).double()
    u = to_independent(d)
    spec = (torch.fft.rfft(u, dim=-1).abs() ** 2).sum(0)
    f = torch.fft.rfftfreq(1000, d=0.01)
    inband = spec[(f >= 20) & (f <= 45)].sum() / spec.sum()
    assert inband > 0.99


def test_gaussian_electrode_noise() -> None:
    g = torch.Generator().manual_seed(0)
    e = gaussian_electrode_noise((5, 9, 1000), 0.1, g)
    assert e.shape == (5, 9, 1000)
    np.testing.assert_allclose(e.std().item(), 0.1, rtol=0.02)
