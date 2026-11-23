"""Models and wrappers (SPEC §4, M4 acceptance)."""

from collections import Counter

import numpy as np
import pytest
import torch
from torch import nn

from ecgxai.data.normalization import Normalizer
from ecgxai.leads import LEADS, from_independent, to_independent
from ecgxai.models import build_model
from ecgxai.models.layers import ResidualSum
from ecgxai.models.wrappers import IndependentInputWrapper, LeadSubsetModel, NormalizedModel

ARCHS = ("resnet1d_wang", "xresnet1d50")
BLOCKS = ("head", "stage4", "stage3", "stage2", "stage1", "stem")
EXPECTED_RESIDUALS = {"resnet1d_wang": 3, "xresnet1d50": 16}


def _model(arch: str, n_classes: int = 5, in_leads: int = 12, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return build_model(arch, n_classes=n_classes, in_leads=in_leads).eval()


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("t", [250, 1000])
@pytest.mark.parametrize("in_leads", [12, 1, 2, 3, 6, 8])
def test_forward_shapes(arch: str, t: int, in_leads: int) -> None:
    m = _model(arch, n_classes=7, in_leads=in_leads)
    with torch.no_grad():
        out = m(torch.randn(2, in_leads, t))
        emb = m.embed(torch.randn(2, in_leads, t))
    assert out.shape == (2, 7) and torch.isfinite(out).all()
    assert emb.ndim == 2 and emb.shape[0] == 2


@pytest.mark.parametrize("arch", ARCHS)
def test_parameter_count(arch: str) -> None:
    n = sum(p.numel() for p in _model(arch).parameters())
    print(f"\n[params] {arch} (12 leads, 5 classes): {n}")
    assert 10_000 < n < 50_000_000


@pytest.mark.parametrize("arch", ARCHS)
def test_relu_not_inplace_and_not_reused(arch: str) -> None:
    m = _model(arch)
    relus = [mod for mod in m.modules() if isinstance(mod, nn.ReLU)]
    assert relus and all(not r.inplace for r in relus)
    calls: Counter[int] = Counter()
    hooks = [r.register_forward_hook(lambda mod, i, o: calls.update([id(mod)])) for r in relus]
    with torch.no_grad():
        m(torch.randn(1, 12, 250))
    for h in hooks:
        h.remove()
    assert set(calls) == {id(r) for r in relus} and set(calls.values()) == {1}


@pytest.mark.parametrize("arch", ARCHS)
def test_residual_sum_modules(arch: str) -> None:
    m = _model(arch)
    sums = [mod for mod in m.modules() if isinstance(mod, ResidualSum)]
    assert len(sums) == EXPECTED_RESIDUALS[arch]
    calls: Counter[int] = Counter()
    hooks = [s.register_forward_hook(lambda mod, i, o: calls.update([id(mod)])) for s in sums]
    with torch.no_grad():
        m(torch.randn(1, 12, 250))
    for h in hooks:
        h.remove()
    assert set(calls.values()) == {1} and len(calls) == len(sums)


@pytest.mark.parametrize("arch", ARCHS)
def test_blocks_for_randomisation(arch: str) -> None:
    m = _model(arch)
    blocks = m.blocks_for_randomisation()
    assert tuple(blocks) == BLOCKS
    seen: set[int] = set()
    for name, mod in blocks.items():
        params = {id(p) for p in mod.parameters()}
        assert params, name
        assert not (params & seen), f"{name} overlaps an earlier block"
        seen |= params
    assert seen == {id(p) for p in m.parameters()}  # the six blocks cover every parameter exactly once
    assert isinstance(m.last_conv_block, nn.Module)


@pytest.mark.parametrize("arch", ARCHS)
def test_captum_saliency_and_gradcam(arch: str) -> None:
    from captum.attr import LayerAttribution, LayerGradCam, Saliency

    m = _model(arch)
    x = torch.randn(2, 12, 1000, requires_grad=True)
    sal = Saliency(m).attribute(x, target=1, abs=False)
    assert sal.shape == x.shape and torch.isfinite(sal).all()
    cam = LayerGradCam(m, m.last_conv_block).attribute(x, target=1)
    assert cam.shape[:2] == (2, 1)
    up = LayerAttribution.interpolate(cam, (1000,))
    assert up.shape == (2, 1, 1000)


def _zero_biases(m: nn.Module) -> None:
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, nn.BatchNorm1d):
                mod.running_mean.zero_()
                mod.running_var.uniform_(0.5, 2.0)
                mod.weight.uniform_(0.5, 1.5)
                mod.bias.zero_()
            elif getattr(mod, "bias", None) is not None:
                mod.bias.zero_()


@pytest.mark.parametrize("arch", ARCHS)
def test_zennit_lrp_conservation(arch: str) -> None:
    from zennit.attribution import Gradient
    from zennit.canonizers import SequentialMergeBatchNorm
    from zennit.composites import EpsilonPlusFlat

    m = _model(arch, seed=1)
    _zero_biases(m)
    x = torch.randn(3, 12, 1000)
    with torch.no_grad():
        logits = m(x)
    target = 2
    one_hot = torch.zeros_like(logits)
    one_hot[:, target] = 1.0
    composite = EpsilonPlusFlat(canonizers=[SequentialMergeBatchNorm()])
    with Gradient(model=m, composite=composite) as attributor:
        out, rel = attributor(x.clone().requires_grad_(True), one_hot * logits)  # seed relevance = target logit
    torch.testing.assert_close(out, logits, rtol=1e-4, atol=1e-5)  # canonizer does not change the function
    ratio = rel.sum(dim=(1, 2)) / logits[:, target]
    print(f"\n[lrp] {arch} relevance/logit: {ratio.tolist()}")
    assert torch.isfinite(rel).all()
    assert ((ratio - 1).abs() < 0.05).all(), ratio


def _normalizer(seed: int = 0) -> Normalizer:
    rng = np.random.default_rng(seed)
    return Normalizer(mu=rng.normal(0, 0.05, 12), sigma=rng.uniform(0.1, 0.3, 12), fitted_on="toy")


def test_normalized_model() -> None:
    inner = _model("resnet1d_wang")
    norm = _normalizer()
    nm = NormalizedModel(inner, norm).eval()
    x = torch.randn(2, 12, 250)
    with torch.no_grad():
        torch.testing.assert_close(nm(x), inner(norm.apply(x)), rtol=0, atol=0)
    assert {n for n, _ in nm.named_buffers()} >= {"mu", "sigma"}
    assert all(not p.requires_grad or n.startswith("model.") for n, p in nm.named_parameters())


def test_lead_subset_model() -> None:
    leads = ("I", "II", "V2")
    inner = _model("resnet1d_wang", in_leads=3)
    norm = _normalizer()
    lm = LeadSubsetModel(inner, leads, norm).eval()
    x = torch.randn(2, 12, 250)
    idx = [LEADS.index(lead) for lead in leads]
    with torch.no_grad():
        torch.testing.assert_close(lm(x), inner(norm.apply(x)[:, idx]), rtol=0, atol=0)
    with pytest.raises(ValueError):
        LeadSubsetModel(inner, ("III",), norm)  # derived limb leads are not allowed as subsets


def test_independent_input_wrapper_exact_and_differentiable() -> None:
    inner = NormalizedModel(_model("resnet1d_wang"), _normalizer()).eval()
    g = torch.Generator().manual_seed(0)
    x0 = torch.randn(2, 12, 250, generator=g)  # identities do not hold: the residual must be carried
    w = IndependentInputWrapper(inner, x0).eval()
    u0 = to_independent(x0)
    with torch.no_grad():
        assert torch.equal(w(u0), inner(x0))
    u = u0.clone().requires_grad_(True)
    w(u)[:, 0].sum().backward()
    assert u.grad is not None and u.grad.abs().sum() > 0
    # a change of u propagates to the derived leads exactly like from_independent
    du = torch.zeros_like(u0)
    du[:, 0, 10] = 0.5
    with torch.no_grad():
        torch.testing.assert_close(w(u0 + du), inner(x0 + from_independent(du)), rtol=1e-6, atol=1e-6)


def test_xresnet_head_bn_fold_exact_and_mergeable() -> None:
    from zennit.canonizers import SequentialMergeBatchNorm

    m = _model("xresnet1d50", seed=2)
    with torch.no_grad():  # non-trivial BN statistics, as after training
        for mod in m.modules():
            if isinstance(mod, nn.BatchNorm1d):
                mod.running_mean.normal_(0, 0.5)
                mod.running_var.uniform_(0.5, 2.0)
                mod.weight.uniform_(0.5, 1.5)
                mod.bias.normal_(0, 0.2)
    f = m.fold_head_bn()
    x = torch.randn(2, 12, 500)
    with torch.no_grad():
        torch.testing.assert_close(f(x), m(x), rtol=1e-4, atol=1e-5)
    assert not any(isinstance(mod, nn.BatchNorm1d) for mod in f.head)
    # every remaining BN directly follows a conv in module order, so the canonizer can merge all of them
    leaves = [mod for mod in f.modules() if not list(mod.children())]
    for prev, mod in zip(leaves, leaves[1:], strict=False):
        if isinstance(mod, nn.BatchNorm1d):
            assert isinstance(prev, nn.Conv1d)
    handles = SequentialMergeBatchNorm().apply(f)
    with torch.no_grad():
        torch.testing.assert_close(f(x), m(x), rtol=1e-4, atol=1e-4)
    for h in handles:
        h.remove()


def test_independent_input_wrapper_with_integrated_gradients() -> None:
    from captum.attr import IntegratedGradients

    inner = NormalizedModel(_model("resnet1d_wang"), _normalizer()).eval()
    x0 = torch.randn(2, 12, 250)
    w = IndependentInputWrapper(inner, x0).eval()
    u0 = to_independent(x0)
    attr, delta = IntegratedGradients(w).attribute(
        u0, baselines=torch.zeros_like(u0), target=1, n_steps=8, return_convergence_delta=True
    )
    assert attr.shape == u0.shape and torch.isfinite(attr).all() and delta.shape == (2,)
