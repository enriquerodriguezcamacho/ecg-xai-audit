"""Regression tests for the 2026-11-23 spec-review fixes of M7-M9 (toy models and maps only, no data)."""

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from ecgxai.data.probes import probe_targets
from ecgxai.glassbox.regions import lr_importance
from ecgxai.leads import GROUPS, INDEPENDENT, LEADS, from_independent, limb_residual_uv, to_independent
from ecgxai.perturb import permute_u
from ecgxai.xai.base import Explanation, XAIContext
from ecgxai.xai.global_ import cohort_profile
from ecgxai.xai.sensitivity import cell_sensitivity
from ecgxai.xai_eval.amplitude import amplitude_tracking
from ecgxai.xai_eval.complexity import entropy, gini
from ecgxai.xai_eval.randomization import _reinit, random_logit

T = 100


def _x(n: int = 6, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return from_independent(torch.randn(n, 8, T, generator=g) * 0.1)


def _ctx(n: int) -> XAIContext:
    return XAIContext(
        ids=np.arange(100, 100 + n),
        train_mean_mv=np.zeros(12),
        noise_lead1_std_mv=0.01,
        normbeat_template=np.zeros((8, 65)),
        normbeat_offset=25,
        rpeaks=[np.array([10 + i]) for i in range(n)],
    )


# ---- M7 / D-016: probe pairs are never dropped silently ----
def test_probe_targets_maps_lafb_and_refuses_unknown() -> None:
    classes = ["AMI", "IMI", "LAFB/LPFB"]
    ids, t = probe_targets([[5, "IMI"], [7, "LAFB"], [9, "AMI"]], classes)
    assert ids.tolist() == [5, 7, 9] and t.tolist() == [1, 2, 0]
    with pytest.raises(ValueError, match="no output"):
        probe_targets([[5, "IMI"], [8, "CLBBB"]], classes)


# ---- M9: random logit ----
def test_xai_context_subset_keeps_records_aligned() -> None:
    c = _ctx(4).subset(np.array([True, False, True, False]))
    assert c.ids.tolist() == [100, 102] and [int(r[0]) for r in c.rpeaks] == [10, 12]
    with pytest.raises(ValueError):
        _ctx(4).subset(np.array([True, False]))


def test_random_logit_excludes_target_and_aligns_context() -> None:
    seen = []

    def explainer(model, x, targets, ctx):
        seen.append((targets.tolist(), ctx.ids.tolist()))
        a = torch.zeros(len(x), len(GROUPS), T)
        for n, t in enumerate(targets.tolist()):
            a[n, t, : 10 * (t + 1)] = 1.0 + torch.arange(10 * (t + 1)) / 100  # class-specific map
        return Explanation("toy", "contribution", a, a)

    x, t = _x(3), torch.tensor([0, 1, 2])
    # record 0: only class 0 is negative and it is the target -> no candidate (NaN); records 1, 2: one candidate each
    y = np.array([[0, 1, 1], [0, 1, 1], [1, 0, 0]])
    r = random_logit(None, explainer, x, t, y, ctx=_ctx(3))
    assert np.isnan(r[0]) and np.isfinite(r[1:]).all()
    targets_cprime, ids_cprime = seen[1]
    assert ids_cprime == [101, 102]  # context follows the kept records
    assert targets_cprime[0] == 0 and targets_cprime[1] in (1,)  # c' != target, c' negative
    assert all(c != tt for c, tt in zip(targets_cprime, [1, 2], strict=True))


def test_reinit_leaves_global_rng_untouched() -> None:
    lin = nn.Linear(4, 2)  # construction itself draws from the global RNG: build it first
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    _reinit(lin, 7)
    assert torch.equal(torch.rand(3), expected)


# ---- M9: Grad-CAM (temporal) at the temporal marginal ----
def test_complexity_temporal_ignores_group_repetition() -> None:
    g = torch.Generator().manual_seed(1)
    temporal = torch.rand(2, T, generator=g)
    rep = temporal[:, None].expand(-1, len(GROUPS), -1).clone()  # how gradcam1d fills group_time
    one = temporal[:, None]
    np.testing.assert_allclose(entropy(rep, temporal=True), entropy(one), rtol=1e-12)
    np.testing.assert_allclose(gini(rep, temporal=True), gini(one), rtol=1e-12)
    np.testing.assert_allclose(entropy(rep) - entropy(rep, temporal=True), np.log(len(GROUPS)), rtol=1e-9)


def test_amplitude_tracking_temporal() -> None:
    x = _x(2)
    u = to_independent(x).double()
    i, ii = INDEPENDENT.index("I"), INDEPENDENT.index("II")
    prec = [INDEPENDENT.index(gr) for gr in GROUPS[1:]]
    amp_t = u[:, [i, ii]].norm(dim=1) + u[:, prec].abs().sum(1)  # (N, T)
    gt = (amp_t / len(GROUPS))[:, None].expand(-1, len(GROUPS), -1).float()
    np.testing.assert_allclose(amplitude_tracking(gt, x, temporal=True), 1.0, atol=1e-6)


# ---- M8 ----
def test_permute_u_is_physical_and_local() -> None:
    x = _x(5)
    perm = torch.tensor([4, 3, 2, 1, 0])
    limb = [INDEPENDENT.index("I"), INDEPENDENT.index("II")]
    xp = permute_u(x, limb, perm)
    np.testing.assert_allclose(limb_residual_uv(xp.numpy())["III"], limb_residual_uv(x.numpy())["III"], atol=1e-3)
    for lead in ("I", "II", "III", "aVR", "aVL", "aVF"):
        assert torch.allclose(xp[:, LEADS.index(lead)], x[perm][:, LEADS.index(lead)], atol=1e-6)
    for lead in ("V1", "V2", "V3", "V4", "V5", "V6"):
        assert torch.equal(xp[:, LEADS.index(lead)], x[:, LEADS.index(lead)])  # untouched, bit-identical


def test_cohort_profile_signed_uses_abs_denominator_and_zero_maps_are_nan() -> None:
    seg = torch.zeros(2, 6, T)
    seg[:, 0, :50] = 1
    seg[:, 5, 50:] = 1
    a = torch.zeros(2, len(GROUPS), T)
    a[0, 0, :50], a[0, 0, 50:] = 1.0, -1.0  # signed mean 0 -> the old version divided by 0
    p = cohort_profile(a, seg, signed=True)
    present = [0, 5]  # waves 1-4 are absent from seg -> NaN by design
    assert np.isfinite(p[0][:, present]).all() and np.isnan(p[0][:, 1:5]).all()
    assert p[0, 0, 0] > 0 > p[0, 0, 5]
    np.testing.assert_allclose(p[0, 0, 0], -p[0, 0, 5])
    assert np.isnan(p[1]).all()  # all-zero map


def test_cell_sensitivity_batch_invariant() -> None:
    class Lin(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            g = torch.Generator().manual_seed(0)
            self.w = torch.randn(2, 12, T, generator=g)

        def forward(self, x):
            return torch.einsum("nlt,clt->nc", x * x, self.w)

    x, t = _x(7), torch.tensor([0, 1, 0, 1, 0, 1, 0])
    seg = torch.zeros(7, 6, T)
    seg[:, 2, 30:60] = 1
    seg[:, 5, 60:] = 1
    np.testing.assert_allclose(cell_sensitivity(Lin(), x, t, seg, batch=3), cell_sensitivity(Lin(), x, t, seg, batch=7))


def test_lr_importance_matches_by_name_when_imputer_drops_a_column() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=200), "empty": np.nan, "b": rng.normal(size=200)})
    X.loc[:10, "b"] = np.nan
    y = (X["a"] > 0).astype(int)
    p = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
            ("lr", LogisticRegression()),
        ]
    ).fit(X, y)
    imp = lr_importance(p, list(X.columns))
    assert imp["empty"] == 0.0 and imp["a"] > imp["b"]
    names = list(p[:-1].get_feature_names_out(list(X.columns)))
    coef = dict(zip(names, np.abs(p.named_steps["lr"].coef_.ravel()), strict=True))
    assert imp["a"] == coef["a"] and imp["b"] == coef["b"]


# ---- M7 pending items (2026-11-23 afternoon) ----
def _tiny_model():
    from ecgxai.data.normalization import Normalizer
    from ecgxai.models import build_model
    from ecgxai.models.wrappers import NormalizedModel

    torch.manual_seed(0)
    norm = Normalizer(mu=np.zeros(12), sigma=np.ones(12) * 0.2, fitted_on="toy")
    return NormalizedModel(build_model("resnet1d_wang", n_classes=3), norm).eval()


def test_smoothgrad_does_not_depend_on_batching() -> None:
    from ecgxai.xai.smoothgrad import smoothgrad

    m, x, t = _tiny_model(), _x(4), torch.tensor([0, 1, 2, 0])
    full = smoothgrad(m, x, t, _ctx(4)).native
    c = _ctx(4)
    parts = [smoothgrad(m, x[i : i + 2], t[i : i + 2], c.subset(np.arange(4) // 2 == i // 2)).native for i in (0, 2)]
    torch.testing.assert_close(full, torch.cat(parts), rtol=1e-5, atol=1e-6)


def test_every_method_has_recorded_params_and_ig_rules_match_prereg() -> None:
    from ecgxai.xai import ig_baselines as ig
    from ecgxai.xai.registry import EXPLAINERS, method_params
    from ecgxai.xai_eval.criteria import load_prereg

    for name in EXPLAINERS:
        assert isinstance(method_params(name), dict) and method_params(name)
    p36 = load_prereg()["criteria"]["P3.6"]
    assert ig.DELTA_TOL == p36["max_rel_delta"] and ig.N_STEPS_RETRY == p36["retry_n_steps"]


def test_stale_train_stats_cache_is_refused(tmp_path, monkeypatch) -> None:
    import json as _json

    from ecgxai.data.cache import PROCESSED
    from ecgxai.xai import context

    if not (PROCESSED / "meta.parquet").is_file():
        pytest.skip("data/processed absent")
    cache = tmp_path / "_train_stats.npz"
    np.savez(cache, normbeat_template=np.zeros((8, 65)), meta=_json.dumps({"train_ids_sha256": "stale"}))
    monkeypatch.setattr(context, "CACHE", cache)
    with pytest.raises(RuntimeError, match="other train ids"):
        context.train_stats()
