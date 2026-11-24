"""Salience-vs-reliance helpers on toy inputs (SPEC §10, P7)."""

import numpy as np
import pytest
import torch
from torch import nn

from ecgxai.data.segments import WAVES  # noqa: F401  (segments module import keeps the data package initialised)
from ecgxai.leads import LEADS, limb_residual_uv
from ecgxai.xai_eval import reliance as R
from ecgxai.xai_eval.criteria import load_prereg

T = 200


def test_artefact_versions_are_physical_and_masked() -> None:
    rng = np.random.default_rng(0)
    from ecgxai.leads import from_independent

    x = from_independent(torch.from_numpy(rng.normal(0, 0.1, (2, 8, T)))).numpy().astype(np.float32)
    xa, m = R.artefact_versions(x, [np.array([50, 150]), np.array([60])], 1.5, "LL", 40)
    assert xa.shape == x.shape and m.shape == (2, T) and m[0].sum() == 2 and m[1].sum() == 1
    np.testing.assert_allclose(limb_residual_uv(xa)["III"], limb_residual_uv(x)["III"], atol=1e-2)
    assert np.abs(xa - x)[:, :, ~m.any(0)].max() == 0  # nothing changes away from the spike samples


def test_coverage_ratio_and_dlogit() -> None:
    m = np.zeros((2, T), bool)
    m[:, 100] = True
    a = torch.zeros(2, 7, T)
    a[0, :, 99:102] = 1.0  # all mass on the artefact +-1
    a[1] = 1.0  # uniform
    cr = R.artefact_coverage_ratio(a, m)
    assert cr[0] == pytest.approx(T / 3) and cr[1] == pytest.approx(1.0)

    class Lin(nn.Module):
        def forward(self, x):
            return x[:, LEADS.index("II")].sum(-1, keepdim=True).repeat(1, 5)

    x = torch.zeros(3, 12, T)
    xa = x.clone()
    xa[:, LEADS.index("II"), 10] = 1.5
    np.testing.assert_allclose(R.dlogit(Lin(), x, xa, 3), 1.5)


def test_p7_single_seed_logic_and_conjunctive_pooling() -> None:
    pr = load_prereg()

    def mk(dl, ch, cr):
        return {
            "abs_dlogit_median": dl,
            "cd_auroc_change": ch,
            "cr": {"ig": cr},
            "pairs": {"ig": (np.array([cr[0]] * 4), np.array([dl] * 4))},
        }

    per = {0.0: mk(0.05, 0.001, (1.0, 0.8, 1.2)), 0.5: mk(0.6, 0.02, (2.0, 1.5, 2.5)), 0.9: mk(1.5, 0.05, (4.0, 3, 5))}
    good = R.p7_verdicts(per, pr)
    assert good["P7.1_valid"] and good["ig"]["P7.2"] == "not flagged" and good["ig"]["P7.3"] == "tracks"
    bad_ctrl = dict(per)
    bad_ctrl[0.0] = mk(0.3, 0.001, (1.0, 0.8, 1.2))  # rho 0 model already reacts to the artefact -> control invalid
    bad = R.p7_verdicts(bad_ctrl, pr)
    assert not bad["P7.1_valid"] and bad["ig"]["P7.2"] == "inconclusive"
    flag = dict(per)
    flag[0.0] = mk(0.05, 0.001, (3.0, 2.5, 3.5))  # CR CI above the bound at rho 0, no monotone increase
    flagged = R.p7_verdicts(flag, pr)
    assert flagged["ig"]["P7.2"] == "flagged" and flagged["ig"]["P7.3"] == "does not track"

    both = R.p7_pooled({0: good, 1: good})  # same outcome in both seeds -> that outcome
    assert both["P7.1_valid"] is True and both["ig"]["P7.2"] == "not flagged" and both["ig"]["P7.3"] == "tracks"
    fl = R.p7_pooled({0: flagged, 1: flagged})  # fails in both -> fails
    assert fl["ig"]["P7.2"] == "flagged" and fl["ig"]["P7.3"] == "does not track"
    mixed = R.p7_pooled({0: good, 1: flagged})  # seeds disagree -> inconclusive
    assert mixed["ig"]["P7.2"] == "inconclusive" and mixed["ig"]["P7.3"] == "inconclusive"
    assert mixed["ig"]["per_seed"][1]["P7.2"] == "flagged"
    ctrl = R.p7_pooled({0: good, 1: bad})  # control valid in one seed only
    assert ctrl["P7.1_valid"] == "inconclusive" and ctrl["ig"]["P7.3"] == "inconclusive"
    assert R.p7_pooled({0: bad, 1: bad})["P7.1_valid"] is False
    with pytest.raises(ValueError):
        R.p7_pooled({0: good})
