"""Device handling of the XAI / evaluation code (D-035): outputs follow the input device, random draws stay on CPU
generators (same on CPU and GPU), CUDA runs equal CPU runs within tolerance (CUDA tests run on the DGX only)."""

import numpy as np
import pytest
import torch

from ecgxai.data.normalization import Normalizer
from ecgxai.leads import from_independent
from ecgxai.models import build_model
from ecgxai.models.wrappers import NormalizedModel
from ecgxai.utils import resolve_device, runtime_info
from ecgxai.xai.base import XAIContext
from ecgxai.xai.registry import EXPLAINERS
from ecgxai.xai_eval.faithfulness import deletion_curve, random_floor
from ecgxai.xai_eval.randomization import _reinit, cascading_mprt, random_logit

T = 200
CUDA = torch.cuda.is_available()


def _model(device="cpu"):
    torch.manual_seed(0)
    norm = Normalizer(mu=np.zeros(12), sigma=np.ones(12) * 0.2, fitted_on="toy")
    return NormalizedModel(build_model("resnet1d_wang", n_classes=3), norm).eval().to(device)


def _x(n=3, device="cpu"):
    g = torch.Generator().manual_seed(0)
    return from_independent(torch.randn(n, 8, T, generator=g) * 0.3).to(device)


def _ctx(n=3):
    return XAIContext(np.arange(10, 10 + n), np.zeros(12), 0.01, np.zeros((8, 65)), 25, [np.array([50, 150])] * n)


def test_resolve_device_and_runtime_info() -> None:
    assert resolve_device("cpu") == torch.device("cpu")
    with pytest.raises(ValueError):
        resolve_device("tpu")
    if not CUDA:
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            resolve_device("cuda")
    info = runtime_info("cpu")
    assert {"git_sha", "device", "torch", "cuda", "cudnn"} <= set(info) and info["device"] == "cpu"


def test_tf32_is_off_after_import_and_resolve() -> None:
    torch.backends.cudnn.allow_tf32 = True
    resolve_device("cpu")
    assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32


@pytest.mark.parametrize("method", sorted(EXPLAINERS))
def test_explainer_outputs_follow_input_device(method) -> None:
    m, x = _model(), _x()
    e = EXPLAINERS[method](m, x, torch.tensor([0, 1, 2]), _ctx())
    assert e.native.device == x.device and e.group_time.device == x.device and e.group_time.shape == (3, 7, T)


def test_mprt_reinit_is_device_independent_and_deterministic() -> None:
    a, b = torch.nn.Linear(4, 3), torch.nn.Linear(4, 3)
    _reinit(a, 5)
    _reinit(b, 5)
    assert torch.equal(a.weight, b.weight)
    if CUDA:
        c = torch.nn.Linear(4, 3).cuda()
        _reinit(c, 5)
        assert c.weight.device.type == "cuda" and torch.equal(c.weight.cpu(), a.weight)


@pytest.mark.skipif(not CUDA, reason="CUDA tests run on the DGX")
@pytest.mark.parametrize("method", sorted(EXPLAINERS))
def test_cuda_explainers_match_cpu(method) -> None:
    t = torch.tensor([0, 1, 2])
    cpu = EXPLAINERS[method](_model(), _x(), t, _ctx()).group_time
    gpu = EXPLAINERS[method](_model("cuda"), _x(device="cuda"), t.cuda(), _ctx()).group_time.cpu()
    scale = cpu.abs().max().clamp_min(1e-12)
    assert ((gpu - cpu).abs().max() / scale) < 1e-3, method


@pytest.mark.skipif(not CUDA, reason="CUDA tests run on the DGX")
def test_cuda_metrics_match_cpu() -> None:
    from ecgxai.xai.gradients import saliency

    t = torch.tensor([0, 1, 2])
    gt = saliency(_model(), _x(), t, _ctx()).group_time
    for dev in ("cpu", "cuda"):
        m, x = _model(dev), _x(device=dev)
        curves, valid = deletion_curve(m, x, gt, t.to(dev), "zero", train_mean_mv=np.zeros(12))
        floor = random_floor(m, x, t.to(dev), "zero", train_mean_mv=np.zeros(12), n_rankings=2, ids=np.arange(3))
        mprt = cascading_mprt(m, saliency, x, t.to(dev), _ctx(), seed=0)
        if dev == "cpu":
            ref = (curves, floor, mprt["spearman_abs"].to_numpy())
        else:
            np.testing.assert_allclose(curves, ref[0], atol=1e-4, equal_nan=True)
            np.testing.assert_allclose(floor, ref[1], atol=1e-4, equal_nan=True)
            np.testing.assert_allclose(mprt["spearman_abs"].to_numpy(), ref[2], atol=1e-3)


@pytest.mark.skipif(not CUDA, reason="CUDA tests run on the DGX")
def test_cuda_random_logit_matches_cpu() -> None:
    from ecgxai.xai.gradients import saliency

    t, y = torch.tensor([0, 1, 2]), np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    cpu = random_logit(_model(), saliency, _x(), t, y, ctx=_ctx(), seed=0)
    gpu = random_logit(_model("cuda"), saliency, _x(device="cuda"), t.cuda(), y, ctx=_ctx(), seed=0)
    np.testing.assert_allclose(gpu, cpu, atol=1e-3)


@pytest.mark.skipif(not CUDA, reason="CUDA tests run on the DGX")
@pytest.mark.parametrize("method", sorted(EXPLAINERS))
def test_cuda_explainers_are_bit_reproducible(method) -> None:
    resolve_device("cuda")
    m, x, t = _model("cuda"), _x(device="cuda"), torch.tensor([0, 1, 2], device="cuda")
    a = EXPLAINERS[method](m, x, t, _ctx()).group_time
    b = EXPLAINERS[method](m, x, t, _ctx()).group_time
    assert torch.equal(a, b), method
