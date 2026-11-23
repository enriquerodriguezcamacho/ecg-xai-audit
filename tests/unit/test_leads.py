"""Property tests for the complete ecgxai.leads (SPEC §3, M3 acceptance)."""

import numpy as np
import pytest
import torch

from ecgxai.leads import (
    GROUPS,
    INDEPENDENT,
    LEADS,
    LIMB,
    TERRITORIES,
    aggregate_groups,
    from_independent,
    group_segment,
    independent_grad,
    limb_residual_uv,
    propagate_delta,
    to_independent,
)


def _consistent(n: int, t: int, seed: int, dtype=torch.float64) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return from_independent(torch.randn(n, 8, t, generator=g, dtype=dtype))


def test_constants() -> None:
    assert GROUPS == ("limb", "V1", "V2", "V3", "V4", "V5", "V6")
    assert set(TERRITORIES) == {"limb", "septal", "anterior", "lateral"} and TERRITORIES["limb"] == LIMB


@pytest.mark.parametrize("seed", range(3))
def test_roundtrip_when_identities_hold(seed: int) -> None:
    x = _consistent(4, 64, seed)
    torch.testing.assert_close(from_independent(to_independent(x)), x, rtol=0, atol=1e-12)
    u = to_independent(x)
    assert u.shape == (4, 8, 64)
    for k, lead in enumerate(INDEPENDENT):
        assert torch.equal(u[:, k], x[:, LEADS.index(lead)])
    assert limb_residual_uv(x.numpy())["III"].max() < 1e-9


def test_propagate_delta_bit_identical_outside_delta() -> None:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3, 12, 100, generator=g)  # identities do NOT hold here
    x[0, 0, 0] = -0.0
    du = torch.zeros(3, 8, 100)
    du[:, :, 40:60] = torch.randn(3, 8, 20, generator=g)
    out = propagate_delta(x, du)
    untouched = torch.ones(100, dtype=torch.bool)
    untouched[40:60] = False
    assert torch.equal(out[..., untouched], x[..., untouched])
    assert torch.signbit(out[0, 0, 0])  # -0.0 kept bit-identical
    res_in, res_out = limb_residual_uv(x.double().numpy()), limb_residual_uv(out.double().numpy())
    for lead in res_in:
        np.testing.assert_allclose(res_out[lead], res_in[lead], rtol=1e-4, atol=1e-2)


@pytest.mark.parametrize("seed", range(3))
def test_independent_grad_matches_autograd(seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(12, 50, generator=g, dtype=torch.float64)
    u = torch.randn(2, 8, 50, generator=g, dtype=torch.float64, requires_grad=True)
    f = (from_independent(u) * w).sum()
    (auto,) = torch.autograd.grad(f, u)
    analytic = independent_grad(w.expand(2, 12, 50))
    torch.testing.assert_close(analytic, auto, rtol=0, atol=1e-10)


def test_aggregate_groups_contribution_and_sensitivity() -> None:
    g = torch.Generator().manual_seed(0)
    a = torch.randn(3, 12, 40, generator=g, dtype=torch.float64)
    c = aggregate_groups(a, "contribution")
    assert c.shape == (3, 7, 40)
    torch.testing.assert_close(c.sum(dim=1), a.sum(dim=1), rtol=0, atol=1e-12)
    torch.testing.assert_close(c[:, 0], a[:, : len(LIMB)].sum(dim=1))
    s = aggregate_groups(a, "sensitivity")
    ig = independent_grad(a)
    torch.testing.assert_close(s[:, 0], ig[:, :2].norm(dim=1))
    torch.testing.assert_close(s[:, 1:], ig[:, 2:].abs())
    assert (s >= 0).all()
    with pytest.raises(ValueError):
        aggregate_groups(a, "temporal")


def test_group_segment_sums() -> None:
    g = torch.Generator().manual_seed(1)
    a = torch.randn(2, 7, 30, generator=g, dtype=torch.float64)
    seg = torch.zeros(2, 6, 30, dtype=torch.bool)
    seg[:, 0, :10] = True
    seg[:, 5, 10:] = True
    out = group_segment(a, seg)
    assert out.shape == (2, 7, 6)
    torch.testing.assert_close(out[..., 0], a[..., :10].sum(-1))
    torch.testing.assert_close(out.sum(-1), a.sum(-1))
