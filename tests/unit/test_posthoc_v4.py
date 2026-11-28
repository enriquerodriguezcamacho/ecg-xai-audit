"""D-050 / D-051 / D-053 post-hoc scripts on toy inputs (fake fold) and their gates."""

import importlib.util

import numpy as np
import pytest
import torch

from ecgxai.data import REPO_ROOT
from ecgxai.leads import INDEPENDENT, LEADS, derive_limb


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = _load("posthoc_ebm_audit")
K = _load("posthoc_kar_triplets")
P = _load("posthoc_p7_threshold")


@pytest.mark.parametrize("mod,code", [(E, "D-050"), (K, "D-051"), (P, "D-053")])
def test_gates(mod, code, tmp_path) -> None:
    with pytest.raises(SystemExit, match=code):
        mod.check_gate(tmp_path)


def test_ebm_top_terms_and_local_contributions() -> None:
    t = E.top_terms(["a", "b", "c", "d"], np.array([0.1, 0.4, 0.0, 0.3]), k=3)
    assert t["term"].tolist() == ["b", "d", "a"] and t["rank"].tolist() == [1, 2, 3]
    loc = E.local_contributions(["x", "y", "x & y"], np.array([0.2, -1.0, 0.5]), {"x": 3.0, "y": 4.0}, -1.0)
    assert loc["term"].tolist() == ["y", "x & y", "x"]  # sorted by |contribution|
    assert np.isnan(loc.set_index("term").loc["x & y", "value"])
    assert loc["logit"].iloc[0] == pytest.approx(-1.0 + 0.2 - 1.0 + 0.5)


def test_kar_input_keeps_leads_and_regenerates_limb() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 12, 50)
    x[:, :6] = derive_limb(x[:, 0], x[:, 1])  # a consistent toy ECG: limb leads derived from I and II
    mu = torch.full((12,), 0.5)
    out = K.kar_input(x, ("I", "V2", "V5"), mu)
    for lead in INDEPENDENT:
        k = LEADS.index(lead)
        if lead in ("I", "V2", "V5"):
            assert torch.allclose(out[:, k], x[:, k])
        else:
            assert torch.allclose(out[:, k], torch.full_like(out[:, k], 0.5))
    i, ii = out[:, LEADS.index("I")], out[:, LEADS.index("II")]
    assert torch.allclose(out[:, LEADS.index("III")], ii - i, atol=1e-6)  # derived leads regenerated


def test_kar_rank_table_and_summary() -> None:
    subsets = [("I", "II", "V2"), ("I", "V1", "V2"), ("V1", "V2", "V3"), ("II", "V4", "V5")]
    t = K.rank_table(subsets, [0.80, 0.70, 0.60, 0.75])
    row = t.set_index("leads").loc["I,II,V2"]
    assert row["rank"] == 1 and row["percentile"] == 100.0 and row["n_limb"] == 2
    s = K.summarise(t).set_index("group")
    assert s.loc["subset I,II,V2", "rank"] == 1
    assert s.loc["1 limb leads", "n"] == 2 and s.loc["0 limb leads", "max"] == pytest.approx(0.60)


def _per_seed(abs_dlogit_rho0: float) -> dict:
    rng = np.random.default_rng(0)
    cr_high, d = rng.uniform(2, 3, 40), rng.uniform(0, 1, 40)

    def rho(dl: float, cr: np.ndarray) -> dict:
        return {
            "abs_dlogit_median": dl,
            "cd_auroc_change": 0.0,
            "cr": {"m": (float(np.median(cr)), float(np.quantile(cr, 0.1)), float(np.quantile(cr, 0.9)))},
            "pairs": {"m": (cr, d)},
        }

    return {s: {0.0: rho(abs_dlogit_rho0, cr_high), 0.5: rho(1.0, cr_high), 0.9: rho(5.0, cr_high)} for s in (0, 1)}


def test_p7_bound_only_changes_validity() -> None:
    from ecgxai.xai_eval.criteria import load_prereg

    pr = load_prereg()
    wide = P.with_bound(pr, 0.2)
    assert wide["criteria"]["P7.1"]["rho0_max_median_abs_dlogit"] == 0.2
    assert pr["criteria"]["P7.1"]["rho0_max_median_abs_dlogit"] == 0.1  # the original is not modified
    per_seed = _per_seed(0.15)
    strict, loose = P.verdicts(per_seed, pr), P.verdicts(per_seed, wide)
    assert strict["pooled"]["P7.1_valid"] is False and loose["pooled"]["P7.1_valid"] is True
    assert strict["pooled"]["m"]["P7.2"] == "inconclusive" and loose["pooled"]["m"]["P7.2"] == "flagged"
