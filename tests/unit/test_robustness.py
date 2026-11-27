"""P4.1 robustness (LLE, average sensitivity) on toy models: invariances, the label-set rule, determinism."""

import numpy as np
import torch
from torch import nn

from ecgxai.data.normalization import Normalizer
from ecgxai.leads import from_independent, limb_residual_uv
from ecgxai.models import build_model
from ecgxai.models.wrappers import NormalizedModel
from ecgxai.xai.base import XAIContext
from ecgxai.xai.registry import EXPLAINERS
from ecgxai.xai.smoothgrad import electrode_noise_like
from ecgxai.xai_eval.robustness import _gen, p41_verdict, robustness

T = 200


class Lin(nn.Module):
    """Linear logits: the saliency map does not depend on x."""

    def __init__(self) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(1)
        self.w = nn.Parameter(torch.randn(3, 12, T, generator=g) * 0.01)
        self.mu = torch.zeros(12, 1)

    def forward(self, x):
        return torch.einsum("nlt,clt->nc", x, self.w)


def _x(n=4):
    g = torch.Generator().manual_seed(0)
    return from_independent(torch.randn(n, 8, T, generator=g) * 0.3)


def _ctx(n=4):
    return XAIContext(np.arange(10, 10 + n), np.zeros(12), 0.01, np.zeros((8, 65)), 25, [np.array([50, 150])] * n)


def test_noise_keeps_limb_identities_and_is_per_record() -> None:
    x = _x(2)
    e = electrode_noise_like(x[:1], 0.05, _gen(0, 10, 3))
    res = limb_residual_uv((x[:1] + e).numpy())
    assert max(float(np.max(v)) for v in res.values()) < 1e-2
    assert torch.equal(e, electrode_noise_like(x[:1], 0.05, _gen(0, 10, 3)))
    assert not torch.equal(e, electrode_noise_like(x[:1], 0.05, _gen(0, 11, 3)))


def test_gradient_of_a_linear_model_is_perfectly_robust() -> None:
    m, x, t = Lin(), _x(), torch.tensor([0, 1, 2, 0])
    r = robustness(m, EXPLAINERS["saliency"], x, t, _ctx(), np.full(3, 2.0), 0.0065, n=5)
    np.testing.assert_allclose(r["avg_sensitivity"], 0, atol=1e-9)
    np.testing.assert_allclose(r["lle"], 0, atol=1e-9)
    assert (r["n_kept"] == 5).all()


def test_input_control_is_sensitive_and_deterministic() -> None:
    m, x, t = Lin(), _x(), torch.tensor([0, 1, 2, 0])
    a = robustness(m, EXPLAINERS["input"], x, t, _ctx(), np.full(3, 2.0), 0.0065, n=4)
    b = robustness(m, EXPLAINERS["input"], x, t, _ctx(), np.full(3, 2.0), 0.0065, n=4)
    assert (a["avg_sensitivity"] > 0).all() and (a["lle"] > 0).all()
    np.testing.assert_array_equal(a["avg_sensitivity"], b["avg_sensitivity"])
    bigger = robustness(m, EXPLAINERS["input"], x, t, _ctx(), np.full(3, 2.0), 0.065, n=4)
    assert np.median(bigger["avg_sensitivity"]) > np.median(a["avg_sensitivity"])


def test_copies_that_change_the_label_set_are_dropped() -> None:
    torch.manual_seed(0)
    norm = Normalizer(mu=np.zeros(12), sigma=np.ones(12) * 0.2, fitted_on="toy")
    m = NormalizedModel(build_model("resnet1d_wang", n_classes=3), norm).eval()
    x, t = _x(), torch.tensor([0, 1, 2, 0])
    with torch.no_grad():
        p = torch.sigmoid(m(x)).numpy()
    thr = np.median(p, axis=0)  # thresholds right at the scores: large noise flips labels
    r = robustness(m, EXPLAINERS["saliency"], x, t, _ctx(), thr, 3.0, n=6)
    assert (r["n_kept"] < 6).any()
    assert np.isnan(r["avg_sensitivity"][r["n_kept"] == 0]).all()
    assert np.isfinite(r["avg_sensitivity"][r["n_kept"] > 0]).all()


def test_p41_verdict() -> None:
    assert p41_verdict(np.array([0.1, 0.2, np.nan]), 0.5) == "robust"
    assert p41_verdict(np.array([0.6, 0.7, 0.4]), 0.5) == "not robust"
    assert p41_verdict(np.array([np.nan]), 0.5) == "not evaluable"


def test_label_reading_checks_refused_on_fold10_probe_sets_before_the_unlock(tmp_path) -> None:
    import pytest

    from ecgxai.xai.registry import check_label_checks_allowed

    flag = tmp_path / "flag"
    check_label_checks_allowed("probe_val", {"random_logit"}, flag)  # development: allowed
    check_label_checks_allowed("probe_" + "test", {"mprt", "robustness"}, flag)  # no label read: allowed
    with pytest.raises(PermissionError, match="D-038"):
        check_label_checks_allowed("probe_" + "test", {"random_logit", "mprt"}, flag)
    flag.write_text("")
    check_label_checks_allowed("probe_" + "test", {"random_logit"}, flag)  # after the unlock
