"""D-030 / D-032 IG-baseline selection on synthetic battery outputs."""

import pandas as pd

from ecgxai.xai_eval.ig_selection import select, selection_with_robustness


def _summary(scores: dict, amp: dict) -> pd.DataFrame:
    rows = []
    for m, by_s in scores.items():
        for s, v in by_s.items():
            for mode in ("deletion", "insertion"):
                rows.append(
                    {"check": f"P3.1_{mode}", "method": m, "metric": "rel_improvement", "strategy": s, "median": v}
                )
    for m, v in amp.items():
        rows.append({"check": "amplitude", "method": m, "metric": "spearman", "strategy": None, "median": v})
    return pd.DataFrame(rows)


AMP = {"ig_zero": 0.5, "ig_lowpass": 0.4, "ig_normbeat": 0.3}


def test_winner_uses_only_fair_informative_strategies() -> None:
    # ig_zero would win on "zero" (circular) and "infill"; on the fair set {mean, interp} ig_lowpass is best
    s = _summary(
        {
            "ig_zero": {"zero": 0.9, "mean": 0.1, "interp": 0.1},
            "ig_lowpass": {"zero": 0.2, "mean": 0.3, "interp": 0.3},
            "ig_normbeat": {"infill": 0.9, "mean": 0.2, "interp": 0.2},
        },
        AMP,
    )
    v = {
        "ig_zero": {"P3.6": "pass"},
        "ig_lowpass": {"P3.6": "pass"},
        "ig_normbeat": {"P3.6": "pass"},
        "_P3.2_informative": ["interp", "mean", "zero"],
    }
    r = select(s, v)
    assert r["winner"] == "ig_lowpass" and r["strategies"] == ["interp", "mean"] and r["passes_P3.6"]


def test_p36_eligibility_tie_break_and_empty_case() -> None:
    s = _summary(
        {
            "ig_zero": {"mean": 0.30, "interp": 0.30},
            "ig_lowpass": {"mean": 0.29, "interp": 0.29},
            "ig_normbeat": {"mean": 0.50, "interp": 0.50},
        },
        AMP,
    )
    v = {
        "ig_zero": {"P3.6": "pass"},
        "ig_lowpass": {"P3.6": "pass"},
        "ig_normbeat": {"P3.6": "fail"},
        "_P3.2_informative": ["mean", "interp"],
    }
    r = select(s, v)  # normbeat best but fails P3.6; zero vs lowpass tie (0.01 < 0.02) -> lower amplitude (lowpass)
    assert r["winner"] == "ig_lowpass" and any("tie" in n for n in r["notes"])
    v2 = {m: {"P3.6": "fail"} for m in ("ig_zero", "ig_lowpass", "ig_normbeat")} | {"_P3.2_informative": ["mean"]}
    r2 = select(s, v2)
    assert (
        r2["winner"] == "ig_normbeat" and r2["passes_P3.6"] is False and any("does not pass" in n for n in r2["notes"])
    )


def test_no_informative_fair_strategy_uses_both_and_robustness_flag() -> None:
    s = _summary(
        {
            "ig_zero": {"mean": 0.1, "interp": 0.5},
            "ig_lowpass": {"mean": 0.3, "interp": 0.1},
            "ig_normbeat": {"mean": 0.0, "interp": 0.0},
        },
        AMP,
    )
    v = {m: {"P3.6": "pass"} for m in ("ig_zero", "ig_lowpass", "ig_normbeat")} | {"_P3.2_informative": ["zero"]}
    r = selection_with_robustness(s, v)
    assert r["main"]["strategies"] == ["mean", "interp"] and any(
        "is informative (P3.2)" in n for n in r["main"]["notes"]
    )
    assert r["main"]["winner"] == "ig_zero" and r["robustness_mean_only"]["winner"] == "ig_lowpass"
    assert r["winner_changes_with_mean_only"] is True
