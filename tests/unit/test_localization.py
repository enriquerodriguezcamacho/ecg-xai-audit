"""Localisation metrics on toy maps with known answers (SPEC §9, P6)."""

import numpy as np
import pytest
import torch

from ecgxai.data.segments import SUBWINDOWS, WAVES
from ecgxai.leads import GROUPS
from ecgxai.xai_eval.localization import (
    clinical_mask,
    coverage_ratio,
    load_mask_config,
    relevance_mass,
    relevance_rank,
)

T = 100


def _seg(n: int = 2):
    seg = torch.zeros(n, len(WAVES), T, dtype=torch.bool)
    seg[:, WAVES.index("P"), 0:10] = True
    seg[:, WAVES.index("PR"), 10:20] = True
    seg[:, WAVES.index("QRS"), 20:30] = True
    seg[:, WAVES.index("ST"), 30:40] = True
    seg[:, WAVES.index("T"), 40:60] = True
    seg[:, WAVES.index("TP"), 60:] = True
    sub = torch.zeros(n, len(SUBWINDOWS), T, dtype=torch.bool)
    sub[:, SUBWINDOWS.index("QRS_onset"), 20:24] = True
    sub[:, SUBWINDOWS.index("QRS_early"), 20:25] = True
    sub[:, SUBWINDOWS.index("QRS_terminal"), 26:30] = True
    return seg, sub


def test_real_config_loads_and_lvh_is_a_union() -> None:
    cfg = load_mask_config()
    assert set(cfg["masks"]) == {"IMI", "AMI", "CLBBB", "CRBBB", "LVH", "LAFB"}
    seg, sub = _seg()
    m = clinical_mask("LVH", seg, sub, cfg)
    assert m.shape == (2, 7, T) and m.dtype == torch.bool
    v5 = GROUPS.index("V5")
    assert m[0, v5, 20:30].all() and m[0, v5, 30:60].all() and not m[0, v5, 60:].any()
    v1 = GROUPS.index("V1")
    assert m[0, v1, 20:30].all() and not m[0, v1, 30:60].any()  # ST/T only in V5, V6
    assert not m[0, GROUPS.index("V4")].any()
    imi = clinical_mask("IMI", seg, sub, cfg)
    assert imi[0, 0].sum() == 4 and imi[0, 1:].sum() == 0  # limb x QRS_onset
    with pytest.raises(KeyError):
        clinical_mask("LPFB", seg, sub, cfg)


def test_mass_rank_coverage_known_values() -> None:
    seg, sub = _seg(3)
    mask = clinical_mask("LAFB", seg, sub, load_mask_config())  # limb x QRS: 10 cells of 700
    a = torch.zeros(3, 7, T)
    a[0, 0, 20:30] = 1.0  # all relevance inside
    a[1] = 1.0  # uniform
    a[2, 3, :] = 1.0  # all outside
    a[2, 0, 20:30] = -5.0  # negative contribution inside: ignored for contribution maps
    np.testing.assert_allclose(relevance_mass(a, mask), [1.0, 10 / 700, 0.0])
    np.testing.assert_allclose(coverage_ratio(a, mask), [70.0, 1.0, 0.0])
    rank = relevance_rank(a, mask)
    assert rank[0] == 1.0 and rank[2] == 0.0  # uniform map: rank undefined under ties, not checked
    # sensitivity maps use |A|: the -5 inside now dominates
    assert relevance_mass(a, mask, kind="sensitivity")[2] == pytest.approx(50 / (50 + 100))


def test_zero_map_and_temporal_marginal() -> None:
    seg, sub = _seg(2)
    mask = clinical_mask("CRBBB", seg, sub, load_mask_config())  # 4 groups x 4 samples
    a = torch.zeros(2, 7, T)
    assert np.isnan(relevance_mass(a, mask)).all() and np.isnan(relevance_rank(a, mask)).all()
    temporal = torch.zeros(2, T)
    temporal[:, 26:30] = 1.0
    gc = temporal[:, None].expand(-1, 7, -1).clone()  # how gradcam1d fills group_time
    np.testing.assert_allclose(relevance_mass(gc, mask, kind="temporal"), 1.0)
    np.testing.assert_allclose(coverage_ratio(gc, mask, kind="temporal"), T / 4)
