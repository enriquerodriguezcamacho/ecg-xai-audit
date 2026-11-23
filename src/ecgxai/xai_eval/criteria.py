"""Pass / fail / inconclusive verdicts of PREREGISTRATION P2, P3.1-P3.3, P3.6, P5, P6 and the P9 label (with the
D-021 clarifications), with every threshold read from the hook-frozen configs/prereg.yaml (never from literals).

Three rules the documents leave open were decided by the human before any result (D-023); they are module constants
(a None value would make the functions that need them raise, i.e. fail closed):
- ``P31_MODES``: whether "faithful under s" needs deletion and insertion, or deletion only, or either.
- ``P21_CONFLICT``: the P2.1 verdict when the step-2 median passes (< pass_below) and the all-blocks median fails
  (> fail_above) at the same time.
- ``P31_AUC_STAT``: how per-sample AUCs are aggregated into AUC_m and AUC_rand ("mean" | "median"), and the matching
  statistic of the paired bootstrap of AUC_rand - AUC_m.
"""

from pathlib import Path

import numpy as np
import yaml

from ecgxai.data import REPO_ROOT

PREREG_PATH = REPO_ROOT / "configs" / "prereg.yaml"
PASS, FAIL, INCONCLUSIVE = "pass", "fail", "inconclusive"
P31_MODES: str | None = "both"  # D-023: deletion AND insertion
P21_CONFLICT: str | None = "inconclusive"  # D-023: pass and fail both met -> inconclusive, note in T2
P21_CONFLICT_NOTE = "P2.1 pass (head + stage4) and fail (all blocks) conditions both met -> inconclusive (D-023)"
P31_AUC_STAT: str | None = "mean"  # D-023: mean of per-sample AUCs; paired bootstrap on that mean


def p31_auc_stat(stat: str | None = None) -> str:
    stat = stat if stat is not None else P31_AUC_STAT
    if stat not in ("mean", "median"):
        raise RuntimeError("P3.1 AUC aggregation (P31_AUC_STAT) is not decided yet (docs/decisions.md)")
    return stat


def load_prereg(path: Path = PREREG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _c(prereg: dict, cid: str) -> dict:
    return prereg["criteria"][cid]


def two_sided_rule(median: float, c: dict) -> str:
    """pass if median < pass_below, fail if > fail_above, else inconclusive (P2.2, P2.3); NaN -> inconclusive."""
    if not np.isfinite(median):
        return INCONCLUSIVE
    if median < c["pass_below"]:
        return PASS
    if median > c["fail_above"]:
        return FAIL
    return INCONCLUSIVE


def p21(median_after_pass_blocks: float, median_after_all: float, prereg: dict, conflict: str | None = None) -> str:
    """Cascading MPRT: pass on the median after the pass blocks (head + stage4), fail on the median after all."""
    c = _c(prereg, "P2.1")
    if not (np.isfinite(median_after_pass_blocks) and np.isfinite(median_after_all)):
        return INCONCLUSIVE
    passes, fails = median_after_pass_blocks < c["pass_below"], median_after_all > c["fail_above"]
    if passes and fails:
        conflict = conflict if conflict is not None else P21_CONFLICT
        if conflict is None:
            raise RuntimeError("P2.1 pass and fail both met: P21_CONFLICT is not decided yet (docs/decisions.md)")
        return conflict
    return PASS if passes else FAIL if fails else INCONCLUSIVE


def p21_with_note(median_after_pass_blocks: float, median_after_all: float, prereg: dict) -> tuple[str, str]:
    """(P2.1 verdict, note); the note is non-empty only for the pass/fail conflict (shown in T2, D-023)."""
    c = _c(prereg, "P2.1")
    conflict = (
        np.isfinite(median_after_pass_blocks)
        and np.isfinite(median_after_all)
        and median_after_pass_blocks < c["pass_below"]
        and median_after_all > c["fail_above"]
    )
    return p21(median_after_pass_blocks, median_after_all, prereg), P21_CONFLICT_NOTE if conflict else ""


def p22(median: float, prereg: dict) -> str:
    return two_sided_rule(median, _c(prereg, "P2.2"))


def p23(median: float, prereg: dict) -> str:
    return two_sided_rule(median, _c(prereg, "P2.3"))


def relative_improvement(auc_m: float, auc_rand: float, mode: str) -> float:
    """P3.1: (AUC_rand - AUC_m) / AUC_rand for deletion, (AUC_m - AUC_rand) / AUC_rand for insertion."""
    if mode == "deletion":
        return (auc_rand - auc_m) / auc_rand
    if mode == "insertion":
        return (auc_m - auc_rand) / auc_rand
    raise ValueError(mode)


def faithful_in_mode(rel: float, diff_ci_low: float, prereg: dict) -> bool:
    """One mode of P3.1: rel >= min_rel_improvement and the paired CI of the improvement (AUC_rand - AUC_m for
    deletion, AUC_m - AUC_rand for insertion) lies above 0."""
    c = _c(prereg, "P3.1")
    return bool(np.isfinite(rel) and rel >= c["min_rel_improvement"] and diff_ci_low > 0)


def faithful_under(by_mode: dict[str, bool], modes: str | None = None) -> bool:
    """P3.1 per strategy from the per-mode results ({"deletion": bool, "insertion": bool})."""
    modes = modes if modes is not None else P31_MODES
    if modes is None:
        raise RuntimeError("P3.1 deletion/insertion combination (P31_MODES) is not decided yet (docs/decisions.md)")
    if modes == "both":
        return by_mode["deletion"] and by_mode["insertion"]
    if modes == "deletion":
        return by_mode["deletion"]
    if modes == "either":
        return by_mode["deletion"] or by_mode["insertion"]
    raise ValueError(modes)


def informative_strategies(faithful: dict[str, dict[str, bool]], controls: set[str]) -> list[str]:
    """P3.2: strategies under which at least one non-control method is faithful. faithful[method][strategy]."""
    strategies = sorted({s for m in faithful.values() for s in m})
    return [s for s in strategies if any(f[s] for m, f in faithful.items() if m not in controls and s in f)]


def p33(faithful_by_strategy: dict[str, bool], informative: list[str], prereg: dict) -> str:
    """P3.3 over informative strategies: faithful (all), partially (>= partially_min_fraction), else not faithful.
    With no informative strategy the overall label is not defined -> "inconclusive"."""
    if not informative:
        return INCONCLUSIVE
    k = sum(bool(faithful_by_strategy.get(s, False)) for s in informative)
    if k == len(informative):
        return "faithful"
    if k / len(informative) >= _c(prereg, "P3.3")["partially_min_fraction"]:
        return "partially"
    return "not faithful"


def ig_rel_delta(convergence_delta: np.ndarray, abs_gap: np.ndarray) -> np.ndarray:
    """|delta| / |f(x) - f(b)| per sample; a zero gap counts as failing unless delta is 0 (literal P3.6 rule)."""
    return np.abs(np.asarray(convergence_delta, float)) / np.maximum(np.abs(np.asarray(abs_gap, float)), 1e-12)


def p36(rel_delta: np.ndarray, prereg: dict) -> str:
    """IG completeness on the stored (post-retry) deltas: |delta| / |f(x) - f(b)| < max_rel_delta for at least
    min_fraction_samples of the samples."""
    c = _c(prereg, "P3.6")
    r = np.asarray(rel_delta, float)
    r = r[np.isfinite(r)]
    if not len(r):
        return INCONCLUSIVE
    return PASS if (r < c["max_rel_delta"]).mean() >= c["min_fraction_samples"] else FAIL


def p51(diff_group_vs_gs: tuple[float, float, float], diff_gs_vs_time: tuple[float, float, float]) -> str:
    """H-agree supported if both paired differences (coarser - finer) have CIs above 0."""
    return "supported" if diff_group_vs_gs[1] > 0 and diff_gs_vs_time[1] > 0 else "not supported"


def p52(median: float, prereg: dict) -> str:
    if not np.isfinite(median):
        return INCONCLUSIVE
    return "stable" if median >= _c(prereg, "P5.2")["stable_min_median_spearman"] else "not stable"


def p54(diff_seed_minus_method: tuple[float, float, float]) -> str:
    """Supported if median seed-pair Spearman - median method-pair Spearman has a CI above 0."""
    return "supported" if diff_seed_minus_method[1] > 0 else "not supported"


def p61(median_ci: tuple[float, float, float], prereg: dict) -> bool:
    """Plausible for the subclass if the CI lower bound of the median coverage ratio exceeds ci_lower_above."""
    return bool(np.isfinite(median_ci[1]) and median_ci[1] > _c(prereg, "P6.1")["ci_lower_above"])


def p9_label(v: dict, prereg: dict) -> tuple[str, str]:
    """(label, note) of the trust scorecard (P9 with D-021).

    ``v`` keys: P2.1, P2.2 (pass/fail/inconclusive), P3.3 (faithful/partially/...), P4.1 ("robust" or other),
    P7.2 ("not flagged" | "flagged" | "inconclusive" | "not evaluated"), P7.1_valid (bool or None).
    """
    p9 = prereg["P9"]
    assert p9["order"] == ["trustworthy", "use_with_caution", "not_trustworthy"]
    p72_ok = v.get("P7.2") == "not flagged" and v.get("P7.1_valid") is True
    caution = (v.get("P2.1") == PASS or v.get("P2.2") == PASS) and v.get("P3.3") in ("partially", "faithful")
    core = v.get("P2.1") == PASS and v.get("P2.2") == PASS and v.get("P3.3") == "faithful" and v.get("P4.1") == "robust"
    if core and p72_ok:
        return "trustworthy", ""
    if core and not p72_ok and v.get("P7.2") != "flagged":
        note = "P7.2 not evaluable (inconclusive or P7.1 invalid control): highest label use_with_caution (D-021)"
        return "use_with_caution", note
    if caution:
        return "use_with_caution", ""
    return "not_trustworthy", ""


__all__ = [
    "load_prereg",
    "p21",
    "p22",
    "p23",
    "relative_improvement",
    "faithful_in_mode",
    "faithful_under",
    "informative_strategies",
    "p33",
    "p36",
    "p51",
    "p52",
    "p54",
    "p61",
    "p9_label",
]
