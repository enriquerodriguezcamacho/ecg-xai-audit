"""D-048: attribution shares by sex on toy maps; stratification by class; Holm; the gate."""

import importlib.util

import numpy as np
import pytest

from ecgxai.data import REPO_ROOT

_spec = importlib.util.spec_from_file_location("posthoc_expl_sex", REPO_ROOT / "scripts" / "posthoc_expl_by_sex.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)


def _toy(n: int = 120, t: int = 60, shift: float = 0.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    sex = np.where(np.arange(n) % 2 == 0, "female", "male")
    cls = np.where(np.arange(n) % 4 < 2, "MI", "CD")
    gt = rng.random((n, 7, t)) * 0.1
    gt[:, 0] += 1.0 + shift * (sex == "female")[:, None]  # women: more relevance on the limb group
    seg = np.zeros((n, 6, t), bool)
    for w in range(6):
        seg[:, w, w * 10 : (w + 1) * 10] = True
    return gt, seg, sex, cls, np.arange(n) // 2 * 2 + (np.arange(n) % 2)


def test_shares_sum_to_one() -> None:
    gt, seg, *_ = _toy()
    s = P.shares(gt, seg)
    assert np.allclose(s["group"].sum(1), 1) and np.allclose(s["wave"].sum(1), 1)
    assert np.allclose(s["cell"].sum((1, 2)), 1)


def test_detects_a_shift_and_not_its_absence() -> None:
    gt, seg, sex, cls, pts = _toy(shift=1.0)
    out = P.analyse(gt, seg, sex, cls, pts, n=200, seed=0)
    g = out[(out.scope == "all classes") & (out.level == "group")].set_index("unit")
    assert g.loc["limb", "diff"] > 0 and g.loc["limb", "ci_low"] > 0 and g.loc["limb", "p_holm"] < 0.05
    assert set(out.scope) == {"all classes", "MI", "CD"}
    gt0, seg0, sex0, cls0, pts0 = _toy(shift=0.0, seed=1)
    g0 = P.analyse(gt0, seg0, sex0, cls0, pts0, n=200, seed=0)
    g0 = g0[(g0.scope == "all classes") & (g0.level == "group")].set_index("unit")
    assert g0.loc["limb", "ci_low"] <= 0 <= g0.loc["limb", "ci_high"]


def test_stratification_removes_class_mix() -> None:
    """Class drives the share, sex does not; women are mostly MI: the stratified difference stays near 0."""
    rng = np.random.default_rng(2)
    n, t = 200, 60
    cls = np.where(np.arange(n) < 100, "MI", "CD")
    sex = np.where(rng.random(n) < np.where(cls == "MI", 0.8, 0.2), "female", "male")
    gt = rng.random((n, 7, t)) * 0.1
    gt[cls == "MI", 0] += 2.0
    seg = np.zeros((n, 6, t), bool)
    for w in range(6):
        seg[:, w, w * 10 : (w + 1) * 10] = True
    out = P.analyse(gt, seg, sex, cls, np.arange(n), n=200, seed=0)
    g = out[(out.scope == "all classes") & (out.level == "group")].set_index("unit")
    assert abs(g.loc["limb", "diff"]) < 0.02


def test_holm() -> None:
    assert np.allclose(P.holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


def test_gate(tmp_path) -> None:
    with pytest.raises(SystemExit, match="D-048"):
        P.check_gate(tmp_path)
