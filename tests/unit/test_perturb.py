"""Physically consistent replacement / occlusion (SPEC §3, M3 acceptance; .claude/rules/xai-implementation.md)."""

import numpy as np
import pytest
import torch

from ecgxai.leads import GROUPS, INDEPENDENT, LEADS, limb_residual_uv
from ecgxai.perturb import STRATEGIES, group_mask_to_independent, replace_groups, replace_u

T = 200


def _x(seed: int) -> torch.Tensor:
    """Random ECG-like batch whose limb identities do NOT hold exactly (as in the raw files)."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(4, 12, T, generator=g) * 0.5


def _mask(seed: int, shape) -> torch.Tensor:
    g = torch.Generator().manual_seed(100 + seed)
    m = torch.zeros(shape, dtype=torch.bool)
    for n in range(shape[0]):
        for c in range(shape[1]):
            if torch.rand((), generator=g) < 0.5:
                a = int(torch.randint(0, T - 20, (), generator=g))
                m[n, c, a : a + int(torch.randint(1, 40, (), generator=g))] = True
    return m


def _kw(x: torch.Tensor) -> dict:
    g = torch.Generator().manual_seed(7)
    return {"train_mean_mv": torch.linspace(-0.05, 0.05, 12), "donor": torch.randn(x.shape, generator=g)}


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("seed", range(4))
def test_replace_u_preserves_identities_and_unmasked(strategy: str, seed: int) -> None:
    x = _x(seed)
    m = _mask(seed, (4, 8, T))
    out = replace_u(x, m, strategy, **_kw(x))
    assert out.shape == x.shape and out.dtype == x.dtype
    a, b = limb_residual_uv(x.double().numpy()), limb_residual_uv(out.double().numpy())
    for lead in a:
        np.testing.assert_allclose(b[lead], a[lead], rtol=1e-4, atol=0.05)  # float32 tolerance (µV)
    untouched = ~m.any(dim=1)  # (N, T): no independent lead masked at that sample
    assert torch.equal(out.permute(0, 2, 1)[untouched], x.permute(0, 2, 1)[untouched])
    # unmasked independent leads are bit-identical everywhere
    for k, lead in enumerate(INDEPENDENT):
        keep = ~m[:, k]
        assert torch.equal(out[:, LEADS.index(lead)][keep], x[:, LEADS.index(lead)][keep])


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_replace_groups_preserves_identities(strategy: str) -> None:
    x = _x(9)
    mg = _mask(9, (4, 7, T))
    out = replace_groups(x, mg, strategy, **_kw(x))
    a, b = limb_residual_uv(x.double().numpy()), limb_residual_uv(out.double().numpy())
    for lead in a:
        np.testing.assert_allclose(b[lead], a[lead], rtol=1e-4, atol=0.05)
    mu = group_mask_to_independent(mg)
    assert torch.equal(mu[:, 0], mg[:, GROUPS.index("limb")]) and torch.equal(mu[:, 1], mg[:, 0])
    assert torch.equal(mu[:, 2:], mg[:, 1:])


def test_strategy_values() -> None:
    x = _x(3)
    m = torch.zeros(4, 8, T, dtype=torch.bool)
    m[:, :, 50:60] = True
    kw = _kw(x)
    u_idx = [LEADS.index(lead) for lead in INDEPENDENT]
    z = replace_u(x, m, "zero", **kw)
    assert torch.equal(z[:, u_idx, 50:60], torch.zeros(4, 8, 10))
    mean = replace_u(x, m, "mean", **kw)
    torch.testing.assert_close(mean[:, u_idx, 55], kw["train_mean_mv"][u_idx].expand(4, 8))
    interp = replace_u(x, m, "interp", **kw)
    lo, hi = x[:, u_idx, 49], x[:, u_idx, 60]
    torch.testing.assert_close(interp[:, u_idx, 55], lo + (hi - lo) * 6 / 11, rtol=1e-5, atol=1e-6)
    infill = replace_u(x, m, "infill", **kw)
    torch.testing.assert_close(infill[:, u_idx, 50:60], kw["donor"][:, u_idx, 50:60])
    with pytest.raises(ValueError):
        replace_u(x, m, "infill", train_mean_mv=kw["train_mean_mv"])


def test_interp_edges_and_full_mask() -> None:
    x = _x(4)
    m = torch.zeros(4, 8, T, dtype=torch.bool)
    m[:, :, :10] = True  # run at the start: constant extension of the first unmasked sample
    m[1] = True  # fully masked record: falls back to the train mean
    kw = _kw(x)
    out = replace_u(x, m, "interp", **kw)
    u_idx = [LEADS.index(lead) for lead in INDEPENDENT]
    torch.testing.assert_close(out[0, u_idx, 5], x[0, u_idx, 10])
    torch.testing.assert_close(out[1, u_idx, 100], kw["train_mean_mv"][u_idx])


def test_donor_for_record_without_rr_uses_bank_median() -> None:
    from ecgxai.perturb import DonorBank

    sig = np.stack([np.full((12, 50), float(k), dtype=np.float32) for k in range(3)])
    bank = DonorBank(
        ids=np.array([10, 11, 12]),
        rows=np.arange(3),
        median_rr=np.array([60.0, 80.0, 100.0]),
        first_r=np.array([5, 5, 5]),
        signals=sig,
        seed=0,
    )
    d = bank.donors(np.array([np.nan]), np.array([5]))
    assert float(d[0, 0, 0]) == 1.0  # bank median RR = 80 -> donor row 1
