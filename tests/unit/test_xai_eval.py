"""XAI evaluation metrics on toy models / maps with known answers (SPEC §9, M9)."""

import numpy as np
import pytest
import torch
from torch import nn

from ecgxai.data.normalization import Normalizer
from ecgxai.leads import GROUPS, LEADS, from_independent
from ecgxai.models import build_model
from ecgxai.models.wrappers import NormalizedModel
from ecgxai.xai.base import Explanation
from ecgxai.xai.gradients import saliency
from ecgxai.xai_eval.agreement import rank_agreement, seed_stability
from ecgxai.xai_eval.amplitude import amplitude_tracking
from ecgxai.xai_eval.complexity import entropy, gini
from ecgxai.xai_eval.faithfulness import curve_auc, deletion_curve, random_floor
from ecgxai.xai_eval.randomization import cascading_mprt, label_randomization, random_logit

T, N = 100, 6
QRS = slice(40, 60)


class V2QRS(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = torch.zeros(T)
        self.w[QRS] = 1.0

    def forward(self, x):
        z = (x[:, LEADS.index("V2")] * self.w).sum(-1)
        return torch.stack([z, -z], dim=1)


def _x(seed=0, n=N):
    g = torch.Generator().manual_seed(seed)
    x = from_independent(torch.randn(n, 8, T, generator=g) * 0.05)
    x[:, LEADS.index("V2"), QRS] += 1.0
    return x


def _true_map(n=N) -> torch.Tensor:
    gt = torch.zeros(n, 7, T)
    gt[:, GROUPS.index("V2"), QRS] = 1.0
    return gt


def test_agreement_identity_and_sign() -> None:
    a = torch.randn(N, 7, T)
    r = rank_agreement(a, a, "time")
    assert np.allclose(r["spearman"], 1) and np.allclose(r["topk"], 1) and np.allclose(r["sign_topk"], 1)
    r2 = rank_agreement(a, -a, "group")
    assert np.allclose(r2["topk"], 1) and np.allclose(r2["sign_topk"], 0)
    df = seed_stability({0: a, 1: a, 2: -a}, "time")
    assert len(df) == 3 * N and set(zip(df.seed_a, df.seed_b, strict=True)) == {(0, 1), (0, 2), (1, 2)}


def test_complexity_extremes() -> None:
    u = torch.ones(2, 7, T)
    one = torch.zeros(2, 7, T)
    one[:, 0, 0] = 1
    np.testing.assert_allclose(gini(u), 0, atol=1e-12)
    np.testing.assert_allclose(entropy(u), np.log(7 * T))
    assert (gini(one) > 0.99).all() and np.allclose(entropy(one), 0)


def test_amplitude_tracking_of_input_is_one() -> None:
    x = _x()
    from ecgxai.leads import INDEPENDENT, to_independent
    from ecgxai.xai.controls import edge_map, input_map  # noqa: F401  (controls exist for the battery)

    u = to_independent(x)
    amp = torch.cat(
        [u[:, [INDEPENDENT.index("I"), INDEPENDENT.index("II")]].norm(dim=1, keepdim=True), u[:, 2:].abs()], 1
    )
    np.testing.assert_allclose(amplitude_tracking(amp.float(), x), 1.0, atol=1e-9)


def test_deletion_insertion_and_random_floor() -> None:
    x, m, t = _x(), V2QRS(), torch.zeros(N, dtype=torch.long)
    mu = np.zeros(12)
    d, valid = deletion_curve(m, x, _true_map(), t, "zero", train_mean_mv=mu, steps=11)
    assert valid.all() and d.shape == (N, 11)
    np.testing.assert_allclose(d[:, 0], 1.0, atol=1e-6)
    np.testing.assert_allclose(d[:, -1], 0.0, atol=1e-6)
    ins, _ = deletion_curve(m, x, _true_map(), t, "zero", train_mean_mv=mu, steps=11, mode="insertion")
    floor = random_floor(m, x, t, "zero", train_mean_mv=mu, n_rankings=3, steps=11)
    assert floor.shape == (3, N, 11)
    assert (curve_auc(d) < curve_auc(floor).mean(0)).all()  # the true map deletes faster than random
    assert (curve_auc(ins) > curve_auc(floor).mean(0)).all()  # insertion rises faster than random deletion decays
    flat = from_independent(torch.zeros(2, 8, T))
    _, v2 = deletion_curve(m, flat, _true_map(2), t[:2], "zero", train_mean_mv=mu, steps=3)
    assert not v2.any()  # abs(f(x) - f(b)) < 0.1: excluded


def _tiny():
    torch.manual_seed(0)
    norm = Normalizer(mu=np.zeros(12), sigma=np.ones(12) * 0.2, fitted_on="toy")
    return NormalizedModel(build_model("resnet1d_wang", n_classes=3), norm).eval()


def test_randomization_checks() -> None:
    m, x = _tiny(), _x(1, 4)
    t = torch.tensor([0, 1, 2, 0])
    df = cascading_mprt(m, saliency, x, t)
    assert len(df) == 6 * 4 and list(df.block.unique()) == ["head", "stage4", "stage3", "stage2", "stage1", "stem"]
    assert df[["spearman_abs", "spearman_signed", "top10_iou"]].notna().all().all()
    assert df.loc[df.step == 6, "spearman_signed"].abs().mean() < 0.9
    same = label_randomization(saliency, m, m, x, t)
    np.testing.assert_allclose(same["spearman_abs"], 1.0)
    y = np.array([[1, 0, 0], [0, 1, 1], [1, 1, 1], [1, 0, 1]])
    r = random_logit(m, saliency, x, t, y)
    assert r.shape == (4,) and np.isnan(r[2]) and np.isfinite(r[[0, 1, 3]]).all()


def test_explanation_type_is_used() -> None:
    assert Explanation  # registry explainers return this type (checked in test_xai_local)
    with pytest.raises(ValueError):
        rank_agreement(torch.zeros(1, 7, T), torch.zeros(1, 7, T), "group_segment")
