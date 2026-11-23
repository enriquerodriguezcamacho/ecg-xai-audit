"""Artefact injector and assignment (SPEC §2.3, M3 acceptance)."""

import numpy as np
import pytest

from ecgxai.data.artifact import assign_artifact, inject_spike
from ecgxai.leads import LEADS, limb_residual_uv


def test_spike_signs_and_position() -> None:
    x = np.zeros((12, 1000))
    r = np.array([100, 400, 700])
    out, mask = inject_spike(x, r, amp_mv=1.5, electrode="LL", offset_ms=40)
    idx = np.flatnonzero(mask)
    assert idx.tolist() == [96, 396, 696]
    d = out[:, idx[0]] - x[:, idx[0]]
    lead = {name: d[LEADS.index(name)] for name in LEADS}
    assert lead["I"] == pytest.approx(0.0)
    for name in ("II", "III", "aVF"):
        assert lead[name] == pytest.approx(1.5)
    for name in ("aVR", "aVL"):
        assert lead[name] == pytest.approx(-0.75)
    for i in range(1, 7):
        assert lead[f"V{i}"] == pytest.approx(-0.5)
    assert (out[:, ~mask] == x[:, ~mask]).all()
    assert limb_residual_uv(out[None])["III"].max() < 1e-9


def test_spike_skips_out_of_range() -> None:
    out, mask = inject_spike(np.zeros((12, 1000)), np.array([2, 500]))
    assert np.flatnonzero(mask).tolist() == [496]


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.9])
def test_assign_artifact_rates(rho: float) -> None:
    rng = np.random.default_rng(0)
    y = rng.random(10_000) < 0.3
    a = assign_artifact(y, rho=rho, q=0.3, seed=1)
    assert a.dtype == bool and a.shape == y.shape
    assert abs(a[y].mean() - (0.3 + rho * 0.7)) < 0.02
    assert abs(a[~y].mean() - 0.3 * (1 - rho)) < 0.02
    np.testing.assert_array_equal(a, assign_artifact(y, rho=rho, q=0.3, seed=1))


def test_assign_artifact_refuses_test_fold() -> None:
    y = np.array([True, False, True])
    with pytest.raises(ValueError, match="fold 10"):
        assign_artifact(y, rho=0.5, folds=np.array([1, 9, 10]))
    assert assign_artifact(y, rho=0.5, folds=np.array([1, 9, 9])).shape == (3,)
