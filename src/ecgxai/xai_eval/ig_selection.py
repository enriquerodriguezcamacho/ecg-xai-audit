"""Default IG-baseline selection by the pre-declared rule (D-030, addendum D-032), from the core battery outputs.

Inputs are the battery's summary.csv rows (``check`` in {"P3.1_deletion", "P3.1_insertion", "amplitude"}) and the
verdicts (per method "P3.6"; "_P3.2_informative"). Pure functions; scripts/select_ig_baseline.py writes the result.
"""

import numpy as np
import pandas as pd

CANDIDATES = ("ig_zero", "ig_lowpass", "ig_normbeat")
FAIR_STRATEGIES = ("mean", "interp")  # D-030: zero <-> IG-zero and infill <-> IG-normbeat excluded (circular)
TIE = 0.02


def p31_score(summary: pd.DataFrame, method: str, strategies: list[str]) -> float:
    """Mean P3.1 relative improvement over deletion and insertion and over ``strategies`` (NaN if none present)."""
    rows = summary[
        summary["check"].isin(["P3.1_deletion", "P3.1_insertion"])
        & (summary["method"] == method)
        & summary["strategy"].isin(strategies)
    ]
    return float(rows["median"].mean()) if len(rows) else float("nan")


def amplitude_median(summary: pd.DataFrame, method: str) -> float:
    r = summary[(summary["check"] == "amplitude") & (summary["method"] == method) & (summary["metric"] == "spearman")]
    return float(r["median"].iloc[0]) if len(r) else float("nan")


def select(summary: pd.DataFrame, verdicts: dict, strategies: tuple[str, ...] = FAIR_STRATEGIES) -> dict:
    """Apply D-030 with the given strategy set; returns the winner, every candidate's numbers and notes."""
    informative = [s for s in verdicts.get("_P3.2_informative", []) if s in strategies]
    notes = []
    if not informative:
        informative = list(strategies)
        notes.append(f"no strategy of {list(strategies)} is informative (P3.2): both used (D-030 rule 3)")
    rows = []
    for m in CANDIDATES:
        rows.append(
            {
                "method": m,
                "P3.6": verdicts.get(m, {}).get("P3.6", "not evaluated"),
                "p31_score": p31_score(summary, m, informative),
                "amplitude_median": amplitude_median(summary, m),
            }
        )
    df = pd.DataFrame(rows)
    eligible = df[df["P3.6"] == "pass"]
    empty = eligible.empty
    pool = df if empty else eligible
    pool = pool[np.isfinite(pool["p31_score"])]
    if pool.empty:
        return {"winner": None, "candidates": rows, "strategies": informative, "notes": notes + ["no P3.1 scores"]}
    best = pool["p31_score"].max()
    tied = pool[pool["p31_score"] >= best - TIE]
    if len(tied) > 1:
        winner = tied.sort_values(["amplitude_median", "method"]).iloc[0]["method"]
        notes.append(f"tie within {TIE} on P3.1 among {sorted(tied['method'])}: lower P4.2 amplitude tracking wins")
    else:
        winner = tied.iloc[0]["method"]
    if empty:
        notes.append("no baseline passes P3.6: highest P3.1 chosen, marked 'does not pass P3.6' (label capped, D-030)")
    return {
        "winner": str(winner),
        "passes_P3.6": not empty,
        "candidates": rows,
        "strategies": informative,
        "notes": notes,
    }


def selection_with_robustness(summary: pd.DataFrame, verdicts: dict) -> dict:
    """Main selection on {mean, interp} and the D-032 robustness check on {mean} only."""
    main = select(summary, verdicts, FAIR_STRATEGIES)
    robust = select(summary, verdicts, ("mean",))
    return {
        "rule": "D-030 + D-032",
        "main": main,
        "robustness_mean_only": robust,
        "winner_changes_with_mean_only": main["winner"] != robust["winner"],
    }


__all__ = ["CANDIDATES", "FAIR_STRATEGIES", "select", "selection_with_robustness", "p31_score"]
