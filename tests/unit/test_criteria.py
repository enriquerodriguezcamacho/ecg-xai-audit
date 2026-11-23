"""Verdict rules (P2, P3, P5, P6, P9 with D-021) and aggregation helpers on toy numbers; thresholds from prereg.yaml."""

import numpy as np
import pytest

from ecgxai.xai_eval import criteria as C
from ecgxai.xai_eval.stats import median_ci, paired_diff_ci, summarize, worst_class

PR = C.load_prereg()


def test_thresholds_come_from_prereg() -> None:
    assert PR["criteria"]["P2.2"]["pass_below"] == 0.2 and PR["criteria"]["P3.1"]["min_rel_improvement"] == 0.15


def test_p2_rules() -> None:
    assert C.p22(0.1, PR) == "pass" and C.p22(0.6, PR) == "fail" and C.p22(0.3, PR) == "inconclusive"
    assert C.p23(0.49, PR) == "pass" and C.p23(0.81, PR) == "fail" and C.p23(0.7, PR) == "inconclusive"
    assert C.p22(np.nan, PR) == "inconclusive"
    assert C.p21(0.1, 0.05, PR) == "pass" and C.p21(0.3, 0.6, PR) == "fail" and C.p21(0.3, 0.4, PR) == "inconclusive"
    # D-023: pass and fail conditions both met -> inconclusive, with the T2 note
    assert C.p21(0.1, 0.6, PR) == "inconclusive"
    assert C.p21_with_note(0.1, 0.6, PR) == ("inconclusive", C.P21_CONFLICT_NOTE)
    assert C.p21_with_note(0.1, 0.05, PR) == ("pass", "") and C.p21_with_note(0.3, 0.6, PR) == ("fail", "")
    assert C.p21(0.1, 0.6, PR, conflict="inconclusive") == "inconclusive"


def test_p3_rules() -> None:
    assert C.relative_improvement(0.3, 0.5, "deletion") == pytest.approx(0.4)
    assert C.relative_improvement(0.6, 0.5, "insertion") == pytest.approx(0.2)
    assert C.faithful_in_mode(0.15, 0.01, PR) and not C.faithful_in_mode(0.14, 0.01, PR)
    assert not C.faithful_in_mode(0.5, 0.0, PR)  # CI must exclude 0
    # D-023: deletion AND insertion
    assert C.P31_MODES == "both" and C.p31_auc_stat() == "mean"
    assert not C.faithful_under({"deletion": True, "insertion": False})
    assert not C.faithful_under({"deletion": False, "insertion": True})
    assert C.faithful_under({"deletion": True, "insertion": True})
    assert not C.faithful_under({"deletion": True, "insertion": False}, modes="both")
    assert C.faithful_under({"deletion": True, "insertion": False}, modes="either")
    f = {
        "ig": {"zero": True, "mean": False, "interp": True},
        "sal": {"zero": False, "mean": False, "interp": False},
        "random": {"zero": True, "mean": True, "interp": True},
    }
    inf = C.informative_strategies(f, controls={"random", "input", "edge"})
    assert inf == ["interp", "zero"]  # "mean": only the random control is faithful there -> not informative
    assert C.p33(f["ig"], inf, PR) == "faithful" and C.p33(f["sal"], inf, PR) == "not faithful"
    assert C.p33({"zero": True, "interp": False}, inf, PR) == "partially"  # 1 of 2 = half
    assert C.p33(f["ig"], [], PR) == "inconclusive"
    assert C.p36(np.r_[np.zeros(95), np.ones(5)], PR) == "pass" and C.p36(np.r_[np.zeros(94), np.ones(6)], PR) == "fail"


def test_ig_rel_delta_zero_gap_fails() -> None:
    r = C.ig_rel_delta(np.array([0.0, 0.001, 0.5]), np.array([0.0, 1.0, 0.0]))
    assert r[0] == 0 and r[1] == pytest.approx(0.001) and r[2] > 1e9


def test_p5_p6() -> None:
    assert C.p51((0.1, 0.02, 0.2), (0.05, 0.01, 0.1)) == "supported"
    assert C.p51((0.1, -0.01, 0.2), (0.05, 0.01, 0.1)) == "not supported"
    assert C.p52(0.7, PR) == "stable" and C.p52(0.69, PR) == "not stable"
    assert C.p54((0.1, 0.01, 0.2)) == "supported" and C.p54((0.1, -0.01, 0.2)) == "not supported"
    assert C.p61((1.5, 1.01, 2.0), PR) and not C.p61((1.5, 1.0, 2.0), PR)


def test_p9_label_with_d021() -> None:
    core = {"P2.1": "pass", "P2.2": "pass", "P3.3": "faithful", "P4.1": "robust"}
    assert C.p9_label(core | {"P7.2": "not flagged", "P7.1_valid": True}, PR) == ("trustworthy", "")
    label, note = C.p9_label(core | {"P7.2": "inconclusive", "P7.1_valid": True}, PR)
    assert label == "use_with_caution" and "D-021" in note
    label, note = C.p9_label(core | {"P7.2": "not flagged", "P7.1_valid": False}, PR)
    assert label == "use_with_caution" and note
    assert C.p9_label(core | {"P7.2": "not evaluated", "P7.1_valid": None}, PR)[0] == "use_with_caution"
    assert C.p9_label(core | {"P7.2": "flagged", "P7.1_valid": True}, PR) == ("use_with_caution", "")
    assert C.p9_label({"P2.1": "fail", "P2.2": "pass", "P3.3": "partially"}, PR)[0] == "use_with_caution"
    assert C.p9_label({"P2.1": "fail", "P2.2": "fail", "P3.3": "faithful"}, PR)[0] == "not_trustworthy"
    assert C.p9_label({"P2.1": "pass", "P2.2": "pass", "P3.3": "not faithful"}, PR)[0] == "not_trustworthy"


def test_stats_helpers() -> None:
    s = summarize(np.r_[np.arange(1, 6, dtype=float), np.nan])
    assert s["n"] == 5 and s["n_nan"] == 1 and s["median"] == 3 and s["iqr"] == 2
    assert worst_class(np.array([0.9, 0.8, 0.2, 0.3]), np.array(["A", "A", "B", "B"]), True) == ("B", 0.25)
    rng = np.random.default_rng(0)
    v = rng.normal(1.0, 0.1, 200)
    pts = np.repeat(np.arange(100), 2)
    p, lo, hi = median_ci(v, pts, n=200, seed=0, ci_level=0.95)
    assert lo < p < hi and lo > 0.9 and hi < 1.1
    d, lo, hi = paired_diff_ci(v + 0.5, v, pts, n=200, seed=0, ci_level=0.95, stat="mean")
    assert d == pytest.approx(0.5) and lo == pytest.approx(0.5) and hi == pytest.approx(0.5)


def test_open_rules_still_fail_closed_if_unset(monkeypatch) -> None:
    for name in ("P31_MODES", "P31_AUC_STAT", "P21_CONFLICT"):
        monkeypatch.setattr(C, name, None)
    with pytest.raises(RuntimeError, match="P31_MODES"):
        C.faithful_under({"deletion": True, "insertion": True})
    with pytest.raises(RuntimeError, match="P31_AUC_STAT"):
        C.p31_auc_stat()
    with pytest.raises(RuntimeError, match="P21_CONFLICT"):
        C.p21(0.1, 0.6, PR)
