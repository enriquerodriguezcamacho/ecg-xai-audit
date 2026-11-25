"""Development intervention-table helpers on toy predictions with known answers."""

import numpy as np
import pandas as pd
import pytest

from ecgxai.interventions.dev_tables import diff_vs_reference, fairness_summary, macro_ci, tpr_fpr


def _toy(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, 2)) < 0.4).astype(int)
    good = np.clip(y * 0.6 + rng.random((n, 2)) * 0.5, 0, 1)
    noise = rng.random((n, 2))
    pts = np.repeat(np.arange(n // 2), 2)
    return y, good, noise, pts


def test_macro_ci_and_paired_diff() -> None:
    y, good, noise, pts = _toy()
    p, lo, hi = macro_ci(y, good, pts, n=200, seed=0)
    assert lo <= p <= hi and p > 0.9
    d = diff_vs_reference(y, good, [noise, noise], pts, n=200, seed=0)
    assert d["diff"] > 0.3 and d["ci_low"] > 0 and d["p_value"] < 0.05
    same = diff_vs_reference(y, good, [good], pts, n=200, seed=0)
    assert same["diff"] == 0 and same["ci_low"] == 0 == same["ci_high"]


def test_tpr_fpr_and_fairness_summary() -> None:
    y = np.array([[1, 0], [1, 1], [0, 1], [0, 0]])
    p = np.array([[0.9, 0.1], [0.4, 0.8], [0.6, 0.7], [0.1, 0.2]])
    tpr, fpr = tpr_fpr(y, p, np.array([0.5, 0.5]))
    assert tpr.tolist() == [0.5, 1.0] and fpr.tolist() == [0.5, 0.0]
    yy, good, _, _ = _toy(400, 1)
    ids = np.arange(1000, 1400)
    meta = pd.DataFrame(
        {"sex_label": np.where(np.arange(400) % 2, "female", "male"), "age_clipped": np.linspace(30, 90, 400)},
        index=ids,
    )
    s = fairness_summary(yy, good, ids, meta, allowed=ids)
    assert set(s) == {
        "macro_auroc",
        "auroc_F",
        "auroc_M",
        "auroc_ge80",
        "auroc_lt60",
        "max_tpr_gap_FM",
        "max_eod",
        "macro_f1",
    }
    assert 0 <= s["max_tpr_gap_FM"] <= s["max_eod"] <= 1


def test_fairness_summary_refuses_non_val_a_ids() -> None:
    yy, good, _, _ = _toy(40, 2)
    meta = pd.DataFrame({"sex_label": ["female", "male"] * 20, "age_clipped": [50.0] * 40}, index=np.arange(40))
    with pytest.raises(ValueError):  # choose_thresholds only accepts val_a ids
        fairness_summary(yy, good, np.arange(40), meta, allowed=np.arange(100, 200))


def test_pooled_p83_p84_shapes_and_signs() -> None:
    from ecgxai.interventions.dev_tables import pooled_p83, pooled_p84

    yy, good, noise, pts = _toy(400, 3)
    ids = np.arange(2000, 2400)
    meta = pd.DataFrame({"sex_label": np.where(np.arange(400) % 2, "female", "male"), "age_clipped": 50.0}, index=ids)
    same = pooled_p83(yy, [(noise, noise)] * 3, ids, meta, pts, n=100, seed=0, allowed=ids)  # gap > 0
    assert same["mean_rel_tpr_gap_drop"] == 0 and same["mean_macro_auroc_drop"] == 0
    noisy = np.arange(400) < 200
    r = pooled_p84(yy, [(noise, good)] * 3, noisy, ~noisy, pts, n=100, seed=0)
    assert r["mean_noisy_gain"] > 0.3 and r["gain_ci_low"] > 0 and r["mean_clean_auroc_drop"] < 0
