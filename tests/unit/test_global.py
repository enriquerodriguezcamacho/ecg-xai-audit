"""Global explanations on toy models with known answers (SPEC §8.3, M8)."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from ecgxai.data.segments import WAVES
from ecgxai.glassbox.regions import aggregate_cells, feature_region_map
from ecgxai.leads import GROUPS, LEADS, from_independent
from ecgxai.xai.global_ import (
    cohort_profile,
    glassbox_agreement,
    group_wave_ablation,
    grouped_pfi,
    wave_ablation_importance,
)
from ecgxai.xai.sensitivity import cell_sensitivity, sensitivity_profile

T, N = 100, 200
QRS = slice(40, 60)


class V2QRS(nn.Module):
    """Logit = mean of lead V2 over samples 40-59 (class 0) and its negative (class 1)."""

    def __init__(self) -> None:
        super().__init__()
        self.w = torch.zeros(T)
        self.w[QRS] = 1 / 20

    def forward(self, x):
        z = (x[:, LEADS.index("V2")] * self.w).sum(-1)
        return torch.stack([z, -z], dim=1)


def _data(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    x = from_independent(torch.randn(N, 8, T, generator=g) * 0.1)
    y = torch.randint(0, 2, (N,), generator=g)
    x[:, LEADS.index("V2"), QRS] += 0.5 * y[:, None]  # V2 at QRS carries the label
    seg = torch.zeros(N, len(WAVES), T, dtype=torch.bool)
    seg[:, WAVES.index("QRS"), QRS] = True
    seg[:, WAVES.index("TP")] = ~seg[:, WAVES.index("QRS")]
    yy = np.stack([y.numpy(), 1 - y.numpy()], axis=1)
    return x, yy, seg


def test_cohort_profile_uniform_is_one() -> None:
    _, _, seg = _data()
    p = cohort_profile(torch.ones(N, 7, T), seg)
    assert p.shape == (N, 7, 6)
    np.testing.assert_allclose(p[:, :, [WAVES.index("QRS"), WAVES.index("TP")]], 1.0)
    assert np.isnan(p[:, :, WAVES.index("P")]).all()  # wave absent


def test_grouped_pfi_only_v2_matters() -> None:
    x, y, _ = _data()
    for unit, expect in (("group", "V2"), ("independent_lead", "V2")):
        df = grouped_pfi(V2QRS(), x, y, unit, ["a", "b"], n_repeats=3)
        top = df.groupby("unit")["delta_auroc_mean"].mean()
        assert top.idxmax() == expect and top.drop(expect).abs().max() < 1e-12


def test_wave_and_cell_ablation() -> None:
    x, y, seg = _data(1)
    w = wave_ablation_importance(V2QRS(), x, y, seg, ["a", "b"], np.zeros(12))
    d = w.groupby(["strategy", "wave"])["delta_auroc"].mean()
    for s in ("interp", "mean"):
        assert d[(s, "QRS")] > 0.2 and d[(s, "TP")] == pytest.approx(0.0, abs=1e-12)
    c = group_wave_ablation(V2QRS(), x, y, seg, ["a", "b"], np.zeros(12))
    cell = c.groupby(["group", "wave"])["delta_auroc"].mean()
    assert cell.idxmax() == ("V2", "QRS") and cell.drop(("V2", "QRS")).abs().max() < 1e-12


def test_sensitivity_known_gradient() -> None:
    x, _, seg = _data(2)
    s = cell_sensitivity(V2QRS(), x[:5], torch.zeros(5, dtype=torch.long), seg[:5])
    np.testing.assert_allclose(s[:, GROUPS.index("V2"), WAVES.index("QRS")], np.sqrt(20 * (1 / 20) ** 2), rtol=1e-6)
    assert s[:, GROUPS.index("limb")].max() == 0
    df = sensitivity_profile(V2QRS(), x[:6], torch.tensor([0, 0, 0, 1, 1, 1]), seg[:6], ["a", "b"])
    assert set(df.columns) >= {"class", "group", "wave", "mean", "q50", "q90", "q99", "max", "n"}


def test_region_map_and_agreement() -> None:
    m = feature_region_map(
        [
            "R_Amp_V5",
            "QRS_Dur_Global",
            "ST_Amp_V2",
            "T_Amp_aVL",
            "P_On_II",
            "PR_Int_Global",
            "QT_Int_Global",
            "age",
            "VM_Vel_MaxQRS",
            "QRS_AxisFront_Global",
            "Tp_Amp_V1",
        ]
    )
    got = {r.feature: (r.group, r.wave) for r in m.itertuples() if r.mapped}
    assert got["R_Amp_V5"] == ("V5", "QRS") and got["QRS_Dur_Global"] == ("all", "QRS")
    assert got["ST_Amp_V2"] == ("V2", "ST") and got["T_Amp_aVL"] == ("limb", "T") and got["P_On_II"] == ("limb", "P")
    assert got["PR_Int_Global"] == ("all", "PR") and got["QRS_AxisFront_Global"] == ("limb", "QRS")
    assert got["Tp_Amp_V1"] == ("V1", "T")
    assert set(m.loc[~m["mapped"], "feature"]) == {"QT_Int_Global", "age"}
    cells = aggregate_cells(pd.Series({"R_Amp_V5": 2.0, "QRS_Dur_Global": 7.0}), m)
    assert cells.sum() == pytest.approx(9.0) and cells[GROUPS.index("V5"), WAVES.index("QRS")] == pytest.approx(3.0)
    a = np.arange(42.0).reshape(7, 6)
    r = glassbox_agreement(a, a)
    assert r["spearman"] == pytest.approx(1.0) and r["top5_overlap"] == 1.0
