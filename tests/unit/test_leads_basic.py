"""Basic float64 tests for ecgxai.leads (SPEC §3) and name-based lead reordering."""

import numpy as np
import pytest
import torch

from ecgxai.data import lead_permutation
from ecgxai.leads import DERIVED, INDEPENDENT, LEADS, LIMB, derive_limb, limb_residual_uv


def _idx(lead: str) -> int:
    return LEADS.index(lead)


def test_constants() -> None:
    assert len(LEADS) == 12 and len(set(LEADS)) == 12
    assert LIMB == LEADS[:6]
    assert len(INDEPENDENT) == 8 and set(INDEPENDENT) <= set(LEADS)
    assert set(DERIVED) == {"III", "aVR", "aVL", "aVF"}
    assert set(INDEPENDENT) | set(DERIVED) == set(LEADS)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("batch", [(), (3,), (2, 4)])
def test_derive_limb_matches_formulas(seed: int, batch: tuple[int, ...]) -> None:
    g = torch.Generator().manual_seed(seed)
    i = torch.randn(*batch, 50, generator=g, dtype=torch.float64)
    ii = torch.randn(*batch, 50, generator=g, dtype=torch.float64)
    out = derive_limb(i, ii)
    assert out.shape == (*batch, 6, 50) and out.dtype == torch.float64
    expected = {"I": i, "II": ii, "III": ii - i, "aVR": -(i + ii) / 2, "aVL": i - ii / 2, "aVF": ii - i / 2}
    for k, lead in enumerate(LIMB):
        torch.testing.assert_close(out[..., k, :], expected[lead], rtol=0, atol=1e-12)
    # Goldberger: aVR + aVL + aVF = 0; Einthoven: I + III = II
    s = out[..., LIMB.index("aVR"), :] + out[..., LIMB.index("aVL"), :] + out[..., LIMB.index("aVF"), :]
    assert s.abs().max() < 1e-12
    e = out[..., LIMB.index("I"), :] + out[..., LIMB.index("III"), :] - out[..., LIMB.index("II"), :]
    assert e.abs().max() < 1e-12


def _consistent(n: int, t: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 12, t))
    limb = derive_limb(torch.from_numpy(x[:, _idx("I")]), torch.from_numpy(x[:, _idx("II")])).numpy()
    for k, lead in enumerate(LIMB):
        x[:, _idx(lead)] = limb[:, k]
    return x


def test_limb_residual_zero_on_consistent() -> None:
    res = limb_residual_uv(_consistent(4, 100, 0))
    assert set(res) == set(DERIVED)
    for v in res.values():
        assert v.shape == (4,) and v.dtype == np.float64 and v.max() <= 1e-9


def test_limb_residual_offset_on_iii_only() -> None:
    x = _consistent(3, 100, 1)
    x[1, _idx("III")] += 0.01  # +10 µV on record 1, lead III
    res = limb_residual_uv(x)
    np.testing.assert_allclose(res["III"], [0.0, 10.0, 0.0], atol=1e-9)
    for lead in ("aVR", "aVL", "aVF"):
        assert res[lead].max() <= 1e-9


def test_lead_permutation_by_name() -> None:
    upper = [lead.upper() for lead in LEADS]
    assert lead_permutation(upper) == list(range(12))
    rng = np.random.default_rng(0)
    shuffled = list(rng.permutation(upper))
    perm = lead_permutation(shuffled)
    assert [shuffled[p] for p in perm] == upper
    with pytest.raises(ValueError, match="missing"):
        lead_permutation(upper[:11])
    with pytest.raises(ValueError, match="unknown"):
        lead_permutation([*upper[:11], "V7"])
    with pytest.raises(ValueError, match="duplicate"):
        lead_permutation([*upper[:11], "I"])
