"""D-047: conformal recall and set size by sex on a toy fold; CIs; the gate."""

import importlib.util

import numpy as np
import pytest

from ecgxai.data import REPO_ROOT

_spec = importlib.util.spec_from_file_location("posthoc_crc_sex", REPO_ROOT / "scripts" / "posthoc_conformal_by_sex.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)


def test_by_sex_points_cis_and_difference() -> None:
    rng = np.random.default_rng(0)
    n = 600
    sex = np.where(np.arange(n) % 2 == 0, "female", "male")
    recall = np.where(sex == "female", 0.8, 1.0) + rng.normal(0, 0.01, n)
    recall[::50] = np.nan  # records without labels are excluded from recall only
    size = np.where(sex == "female", 2.0, 1.0)
    t = P.by_sex(recall, size, sex, np.arange(n) // 3, n=200, seed=0).set_index(["group", "metric"])
    f, m = t.loc[("female", "recall")], t.loc[("male", "recall")]
    assert f.value == pytest.approx(np.nanmean(recall[sex == "female"]))
    assert f.n_records == int((~np.isnan(recall) & (sex == "female")).sum())
    assert t.loc[("female", "set_size"), "n_records"] == n // 2
    for row in t.itertuples():
        assert row.ci_low <= row.value <= row.ci_high
    d = t.loc[("female - male", "recall")]
    assert d.value == pytest.approx(f.value - m.value) and d.ci_high < 0 and d.p < 0.05
    assert t.loc[("female - male", "set_size"), "value"] == pytest.approx(1.0)


def test_gate(tmp_path) -> None:
    with pytest.raises(SystemExit, match="D-047"):
        P.check_gate(tmp_path)
