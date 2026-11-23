"""Local explainers and controls on a tiny model (SPEC §8.1-8.2, §8.4; M7 acceptance)."""

import numpy as np
import pytest
import torch

from ecgxai.data.normalization import Normalizer
from ecgxai.leads import INDEPENDENT, LEADS, from_independent, limb_residual_uv, to_independent
from ecgxai.models import build_model
from ecgxai.models.wrappers import NormalizedModel
from ecgxai.xai.base import Explanation, XAIContext
from ecgxai.xai.ig_baselines import BASELINES, normbeat_baseline
from ecgxai.xai.registry import EXPLAINERS, METHOD_SETS, resolve_methods
from ecgxai.xai.smoothgrad import electrode_noise_like
from ecgxai.xai.store import AttributionStore

T = 300
N = 3
NATIVE = {"contribution": (12, 7), "sensitivity": (12,), "temporal": (1,)}


def _model() -> NormalizedModel:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    norm = Normalizer(mu=rng.normal(0, 0.02, 12), sigma=rng.uniform(0.1, 0.2, 12), fitted_on="toy")
    return NormalizedModel(build_model("resnet1d_wang", n_classes=5), norm).eval()


def _x(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(T) / 100
    u = 0.3 * torch.sin(2 * torch.pi * 1.2 * t)[None, None] + 0.1 * torch.randn(N, 8, T, generator=g)
    return from_independent(u).float()


def _ctx() -> XAIContext:
    template = np.stack([np.hanning(65) * (0.5 + 0.1 * k) for k in range(8)]).astype(np.float32)
    return XAIContext(
        ids=np.array([101, 102, 103]),
        train_mean_mv=np.linspace(-0.02, 0.02, 12).astype(np.float32),
        noise_lead1_std_mv=0.02,
        normbeat_template=template,
        normbeat_offset=25,
        rpeaks=[np.array([50, 150, 250])] * N,
        seed=0,
    )


ALL = METHOD_SETS["course"] + METHOD_SETS["controls"]
HEAVY = {"ig_zero", "ig_lowpass", "ig_normbeat", "smoothgrad", "occlusion"}
# heavy methods run in the M7 verification (no -m filter) and `make test-all`, not in the < 60 s `make test`
ALL_MARKED = [pytest.param(m, marks=pytest.mark.slow) if m in HEAVY else m for m in ALL]


def test_method_sets() -> None:
    assert set(METHOD_SETS["controls"]) == {"random", "input", "edge"}
    assert {"saliency", "ixg", "ig_zero", "ig_lowpass", "ig_normbeat", "smoothgrad", "occlusion", "gradcam1d"} <= set(
        METHOD_SETS["course"]
    )
    assert resolve_methods("course,controls") == ALL
    assert resolve_methods("saliency,random") == ["saliency", "random"]


@pytest.mark.parametrize("method", ALL_MARKED)
def test_explanation_shapes_kind_finite_deterministic(method: str) -> None:
    m, x, ctx = _model(), _x(), _ctx()
    targets = torch.tensor([0, 2, 4])
    e = EXPLAINERS[method](m, x, targets, ctx)
    assert isinstance(e, Explanation) and e.method == method
    assert e.native.shape[0] == N and e.native.shape[-1] == T and e.native.shape[1] in NATIVE[e.kind]
    assert e.group_time.shape == (N, 7, T) and e.group_time.dtype == torch.float32
    assert torch.isfinite(e.native).all() and torch.isfinite(e.group_time).all()
    assert not m.training
    e2 = EXPLAINERS[method](m, x, targets, ctx)
    torch.testing.assert_close(e.group_time, e2.group_time)


@pytest.mark.parametrize("name", list(BASELINES))
def test_ig_baselines_satisfy_identities(name: str) -> None:
    x = _x(1) + 0.01 * torch.randn(N, 12, T)  # record identities not exact; the baseline's must be
    b = BASELINES[name](x, _ctx())
    assert b.shape == x.shape
    res = limb_residual_uv(b.double().numpy())
    assert max(v.max() for v in res.values()) < 0.5  # µV (float32 rounding)


def test_normbeat_placed_at_r_peaks() -> None:
    ctx = _ctx()
    b = normbeat_baseline(_x(), ctx)
    u = to_independent(b)
    for r in ctx.rpeaks[0]:
        k = INDEPENDENT.index("V3")
        np.testing.assert_allclose(u[0, k, r - 25 : r + 40].numpy(), ctx.normbeat_template[k], atol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("method", ["ig_zero", "ig_lowpass", "ig_normbeat"])
def test_ig_completeness(method: str) -> None:
    m, x, ctx = _model(), _x(2), _ctx()
    targets = torch.tensor([1, 1, 3])
    e = EXPLAINERS[method](m, x, targets, ctx)
    b = BASELINES[method.removeprefix("ig_")](x, ctx)
    with torch.no_grad():
        idx = torch.arange(N)
        gap = m(x)[idx, targets] - m(b)[idx, targets]
    err = (e.native.sum(dim=(1, 2)) - gap).abs()
    # relative completeness is ill-conditioned when f(x) ~ f(b) (untrained toy model): absolute check there
    ok = torch.where(gap.abs() >= 0.01, err / gap.abs().clamp_min(1e-12) < 0.01, err < 1e-4)
    assert ok.all(), (err, gap)
    assert e.extra["convergence_delta"].shape == (N,)


def test_smoothgrad_noise_is_physically_consistent() -> None:
    g = torch.Generator().manual_seed(0)
    noise = electrode_noise_like(_x(), lead1_std_mv=0.05, generator=g)
    res = limb_residual_uv(noise.double().numpy())
    assert max(v.max() for v in res.values()) < 0.5
    assert abs(noise[:, LEADS.index("I")].std().item() - 0.05) < 0.005


@pytest.mark.slow
def test_occlusion_inputs_are_physically_consistent() -> None:
    from ecgxai.xai.occlusion import occluded_inputs

    x = _x(3) + 0.01 * torch.randn(N, 12, T)
    xs, cover = occluded_inputs(x[0], torch.as_tensor(_ctx().train_mean_mv))
    assert xs.shape[1:] == (12, T) and cover.shape == (len(xs), 7, T)
    a = limb_residual_uv(x[:1].double().numpy())
    b = limb_residual_uv(xs.double().numpy())
    for lead in a:
        np.testing.assert_allclose(b[lead], np.full(len(xs), a[lead][0]), rtol=1e-4, atol=0.05)


def test_controls() -> None:
    m, x, ctx = _model(), _x(), _ctx()
    t = torch.zeros(N, dtype=torch.long)
    r1 = EXPLAINERS["random"](m, x, t, ctx).native
    ctx2 = _ctx()
    ctx2.ids = np.array([103, 102, 101])
    r2 = EXPLAINERS["random"](m, x.flip(0), t, ctx2).native
    torch.testing.assert_close(r1, r2.flip(0))  # seeded per ecg_id, independent of batch position
    assert torch.equal(EXPLAINERS["input"](m, x, t, ctx).native, x)
    edge = EXPLAINERS["edge"](m, x, t, ctx).native
    torch.testing.assert_close(edge[..., 1:], (x[..., 1:] - x[..., :-1]).abs())


def test_store_roundtrip(tmp_path) -> None:
    m, x, ctx = _model(), _x(), _ctx()
    e = EXPLAINERS["saliency"](m, x, torch.tensor([0, 1, 2]), ctx)
    store = AttributionStore(tmp_path)
    path = store.put(
        "run_x",
        "saliency",
        "probe_val",
        e,
        ids=ctx.ids,
        classes=["NORM", "MI", "STTC"],
        targets=np.array([0, 1, 2]),
        params={"abs": False},
        seconds=1.0,
    )
    assert path == tmp_path / "run_x" / "saliency" / "probe_val.npz"
    z = store.get("run_x", "saliency", "probe_val")
    assert z["native"].dtype == np.float16 and z["group_time"].dtype == np.float32
    np.testing.assert_array_equal(z["ids"], ctx.ids)
    assert z["meta"]["params"] == {"abs": False} and "git_sha" in z["meta"]
    with pytest.raises(FileExistsError):
        store.put(
            "run_x", "saliency", "probe_val", e, ids=ctx.ids, classes=["a"], targets=np.zeros(3), params={}, seconds=0.0
        )


def test_probe_test_refused_unless_frozen(tmp_path) -> None:
    from ecgxai.xai.registry import check_split_allowed

    frozen = tmp_path / "frozen_models.yaml"
    check_split_allowed("run_a", "probe_val", frozen)
    with pytest.raises(PermissionError):
        check_split_allowed("run_a", "probe_test", frozen)
    frozen.write_text("runs:\n  - run_a\n")
    check_split_allowed("run_a", "probe_test_sub", frozen)
    with pytest.raises(PermissionError):
        check_split_allowed("run_b", "probe_test", frozen)
