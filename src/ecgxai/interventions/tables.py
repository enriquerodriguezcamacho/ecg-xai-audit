"""Before/after tables of the lead-reduction, fairness and noise interventions (SPEC §11.1-§11.3, PREREGISTRATION
P8.1-P8.4), shared by the development tables (val_a) and the frozen final evaluation.

The caller supplies two loaders that return {"ids", "y", "p", "n_params", "leads"} for a run_id: ``load`` for the set
the table is computed on and ``load_thr`` for the val_a predictions the per-class thresholds are chosen on (the same
loader in development, where thresholds are in-sample; val_a in the final evaluation, where they are frozen).
Paired comparisons reuse the same patient resamples (eval-statistics rules).
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from ecgxai.eval.metrics import choose_thresholds, macro_auroc
from ecgxai.interventions.dev_tables import (
    diff_vs_reference,
    fairness_summary,
    macro_ci,
    pooled_p83,
    pooled_p84,
    subset_auroc,
)
from ecgxai.interventions.fairness import (
    apply_threshold_optimizers,
    fit_threshold_optimizers,
    groups,
    long_table,
    max_tpr_gap,
)

Loader = Callable[[str], dict]


def _thr(load_thr: Loader, run: str, allowed) -> np.ndarray:
    r = load_thr(run)
    return choose_thresholds(r["y"], r["p"], ids=r["ids"], allowed=allowed)


def lead_reduction_roar(load: Loader, rid, ref_run: str, pr: dict, xai: dict[int, str], nb: int, seed: int):
    """ROAR rows (12-lead reference, clinical, XAI-ranked and random subsets per k, own k = 8 run) with P8.1 / P8.2.

    ``xai`` maps k to the run name of the XAI-ranked subset (a clinical run when the subsets are identical)."""
    ref = load(ref_run)
    y, pts = ref["y"], ref["patients"]
    ref_auc = macro_ci(y, ref["p"], pts, nb, seed)
    c1 = pr["criteria"]["P8.1"]
    rows = [
        {
            "k": 12,
            "selection": "12-lead (R1 s0)",
            "leads": "all",
            "eval": "roar",
            "seeds": 1,
            "macro_auroc": ref_auc[0],
            "ci_low": ref_auc[1],
            "ci_high": ref_auc[2],
            "pct_of_12lead": 100.0,
            "n_params": ref["n_params"],
        }
    ]
    for k in c1["ks"]:
        rand = [
            load(rid(f"resnet1d_wang_superdiag_leads_rand_k{k}_{j}", 0)) for j in range(1, c1["roar_random_per_k"] + 1)
        ]
        clin = load(rid(f"resnet1d_wang_superdiag_leads_clin_k{k}", 0)) if k <= 3 else None
        sets = [("clinical", clin)] if clin is not None else []
        if k in xai:
            sets.append(("xai", load(xai[k])))
        sets += [(f"random_{j}", r) for j, r in enumerate(rand, start=1)]
        for sel, r in sets:
            auc = macro_ci(y, r["p"], pts, nb, seed)
            row = {
                "k": k,
                "selection": sel
                + (" (= clinical)" if sel == "xai" and clin is not None and r["run"] == clin["run"] else ""),
                "leads": ",".join(r["leads"]),
                "eval": "roar",
                "seeds": 1,
                "macro_auroc": auc[0],
                "ci_low": auc[1],
                "ci_high": auc[2],
                "pct_of_12lead": 100 * auc[0] / ref_auc[0],
                "n_params": r["n_params"],
            }
            if sel in ("clinical", "xai"):
                d = diff_vs_reference(y, r["p"], [x["p"] for x in rand], pts, nb, seed)
                row |= {
                    "delta_vs_random": d["diff"],
                    "delta_ci_low": d["ci_low"],
                    "delta_ci_high": d["ci_high"],
                    "p_value": d["p_value"],
                }
            if sel == "xai":
                row["P8.1_xai_beats_random"] = bool(d["ci_low"] > 0)
                if clin is not None and r["run"] == clin["run"]:  # same trained run: no evidence either way
                    row["P8.1_xai_matches_clinical"] = "identical subset (by construction)"
                elif clin is not None:
                    dc = diff_vs_reference(y, r["p"], [clin["p"]], pts, nb, seed)
                    row |= {
                        "delta_vs_clinical": dc["diff"],
                        "P8.1_xai_matches_clinical": bool(
                            dc["ci_low"] <= 0 <= dc["ci_high"] or abs(dc["diff"]) < c1["match_abs_diff_below"]
                        ),
                    }
            rows.append(row)
    k8 = load(rid("resnet1d_wang_superdiag_leads_k8", 0))
    auc = macro_ci(y, k8["p"], pts, nb, seed)
    d = diff_vs_reference(y, k8["p"], [ref["p"]], pts, nb, seed)
    rows.append(
        {
            "k": 8,
            "selection": "all independent (own run)",
            "leads": ",".join(k8["leads"]),
            "eval": "roar",
            "seeds": 1,
            "macro_auroc": auc[0],
            "ci_low": auc[1],
            "ci_high": auc[2],
            "pct_of_12lead": 100 * auc[0] / ref_auc[0],
            "n_params": k8["n_params"],
            "delta_vs_12lead": d["diff"],
            "delta12_ci_low": d["ci_low"],
            "delta12_ci_high": d["ci_high"],
            "P8.2_equivalent": bool(abs(d["diff"]) < pr["criteria"]["P8.2"]["max_abs_diff"]),
        }
    )
    return pd.DataFrame(rows)


def fairness_reweight(load: Loader, load_thr: Loader, rid, meta, pr: dict, nb: int, seed: int, allowed=None):
    """R6 vs R1 per matched seed (P8.3) plus the D-033 pooled row; thresholds from ``load_thr`` (val_a)."""
    c3 = pr["criteria"]["P8.3"]
    rows, pairs, thrs = [], [], []
    for s in range(3):
        b_run, m_run = rid("resnet1d_wang_superdiag", s), rid("resnet1d_wang_superdiag_reweight", s)
        base, rw = load(b_run), load(m_run)
        tb, tm = _thr(load_thr, b_run, allowed), _thr(load_thr, m_run, allowed)
        fb = fairness_summary(base["y"], base["p"], base["ids"], meta, thr=tb)
        fr = fairness_summary(rw["y"], rw["p"], rw["ids"], meta, thr=tm)
        drop = 1 - fr["max_tpr_gap_FM"] / fb["max_tpr_gap_FM"]
        rows += [
            {"model": f"R1 s{s}", "mitigation": "none", **fb},
            {
                "model": f"R6 s{s}",
                "mitigation": "sex x age reweighting",
                **fr,
                "tpr_gap_rel_drop": drop,
                "macro_auroc_drop": fb["macro_auroc"] - fr["macro_auroc"],
                "P8.3_success_this_seed": bool(
                    drop >= c3["min_rel_drop_max_tpr_gap"]
                    and fb["macro_auroc"] - fr["macro_auroc"] <= c3["max_macro_auroc_drop"]
                ),
            },
        ]
        pairs.append((base["p"], rw["p"]))
        thrs.append((tb, tm))
    df = _with_seed_summary(
        pd.DataFrame(rows), "R6", ["tpr_gap_rel_drop", "macro_auroc_drop", "max_tpr_gap_FM", "macro_auroc"]
    )
    ref = load(rid("resnet1d_wang_superdiag", 0))
    pool = pooled_p83(ref["y"], pairs, ref["ids"], meta, ref["patients"], nb, seed, thresholds=thrs)
    pool["P8.3_success_pooled_D033"] = bool(
        pool["mean_rel_tpr_gap_drop"] >= c3["min_rel_drop_max_tpr_gap"]
        and pool["drop_ci_low"] > 0
        and pool["mean_macro_auroc_drop"] <= c3["max_macro_auroc_drop"]
    )
    pooled = {"model": "R6 vs R1, 3 matched seeds (D-033 pooled)", "mitigation": "pooled", **pool}
    return pd.concat([df, pd.DataFrame([pooled])], ignore_index=True)


def noise_tables(load: Loader, rid, meta, pr: dict, nb: int, seed: int) -> dict[str, pd.DataFrame]:
    """R7 (noise augmentation, P8.4 per seed + D-033 pooled) and R8 (band-pass) vs R1 on all / clean / noisy / drift /
    static / burst / paced (SPEC §11.3; drift, static, burst = PTB-XL baseline_drift, static_noise, burst_noise, D-041).
    P8.4 stays defined on the pre-registered noisy subset."""
    ref = load(rid("resnet1d_wang_superdiag", 0))
    ids, y, pts = ref["ids"], ref["y"], ref["patients"]
    q = meta.loc[ids, ["noisy", "drift", "static", "burst", "paced"]].astype(bool)
    subsets = {
        "all": np.ones(len(ids), bool),
        "clean": ~(q["noisy"] | q["paced"]).to_numpy(),
        "noisy": q["noisy"].to_numpy(),
        "drift": q["drift"].to_numpy(),
        "static": q["static"].to_numpy(),
        "burst": q["burst"].to_numpy(),
        "paced": q["paced"].to_numpy(),
    }
    c4 = pr["criteria"]["P8.4"]
    out = {}
    for name, grid in (
        ("noise_aug", "resnet1d_wang_superdiag_noiseaug"),
        ("bandpass", "resnet1d_wang_superdiag_bandpass"),
    ):
        rows, pairs = [], []
        for s in range(3):
            base, m = load(rid("resnet1d_wang_superdiag", s)), load(rid(grid, s))
            pairs.append((base["p"], m["p"]))
            for sub, mask in subsets.items():
                for label, r in ((f"R1 s{s}", base), (f"{'R7' if name == 'noise_aug' else 'R8'} s{s}", m)):
                    a_, lo, hi, n_ = subset_auroc(y, r["p"], mask, pts, nb, seed)
                    rows.append(
                        {"model": label, "subset": sub, "n": n_, "macro_auroc": a_, "ci_low": lo, "ci_high": hi}
                    )
            if name == "noise_aug":
                nz, cl = subsets["noisy"], subsets["clean"]
                dn = diff_vs_reference(y[nz], m["p"][nz], [base["p"][nz]], pts[nz], nb, seed)
                dc = (
                    macro_ci(y[cl], base["p"][cl], pts[cl], nb, seed)[0]
                    - macro_ci(y[cl], m["p"][cl], pts[cl], nb, seed)[0]
                )
                rows.append(
                    {
                        "model": f"R7 s{s} vs R1 s{s}",
                        "subset": "P8.4",
                        "noisy_delta": dn["diff"],
                        "noisy_ci_low": dn["ci_low"],
                        "noisy_ci_high": dn["ci_high"],
                        "clean_auroc_drop": dc,
                        "P8.4_success_this_seed": bool(dn["ci_low"] > 0 and dc <= c4["max_clean_auroc_drop"]),
                    }
                )
        if name == "noise_aug":
            pool = pooled_p84(y, pairs, subsets["noisy"], subsets["clean"], pts, nb, seed)
            pool["P8.4_success_pooled_D033"] = bool(
                pool["mean_noisy_gain"] > 0
                and pool["gain_ci_low"] > 0
                and pool["mean_clean_auroc_drop"] <= c4["max_clean_auroc_drop"]
            )
            rows.append({"model": "R7 vs R1, 3 matched seeds (D-033 pooled)", "subset": "P8.4 pooled", **pool})
        out[name] = pd.DataFrame(rows)
    return out


def fairness_postprocessing(load: Loader, load_thr: Loader, rid, meta, pr: dict, allowed=None):
    """SPEC §11.2 ThresholdOptimizer mitigation (fitted on each R1 seed's val_a predictions, applied unchanged to the
    evaluated set) next to R6 reweighting, with P8.3 applied per seed, and the long table (sex and age groups) of R1
    (val_a thresholds), R1 + ThresholdOptimizer and R6. Returns (summary, long)."""
    c3 = pr["criteria"]["P8.3"]
    summ, longs = [], []
    for s in range(3):
        b_run, m_run = rid("resnet1d_wang_superdiag", s), rid("resnet1d_wang_superdiag_reweight", s)
        base, rw, va = load(b_run), load(m_run), load_thr(b_run)
        ids, y = base["ids"], base["y"]
        sex = meta.loc[ids, "sex_label"].to_numpy()
        f, m = sex == "female", sex == "male"
        grp = groups(meta, ids)
        classes = base.get("classes") or [f"c{k}" for k in range(y.shape[1])]
        tb = _thr(load_thr, b_run, allowed)
        tos = fit_threshold_optimizers(
            va["y"], va["p"], meta.loc[va["ids"], "sex_label"].to_numpy(), ids=va["ids"], allowed=allowed
        )
        pred_none, pred_to = base["p"] >= tb[None, :], apply_threshold_optimizers(tos, base["p"], sex, seed=0)
        pred_rw = rw["p"] >= _thr(load_thr, m_run, allowed)[None, :]
        g0 = max_tpr_gap(y, pred_none, f, m)
        for label, mit, p, pred in (
            (f"R1 s{s}", "none (val_a thresholds)", base["p"], pred_none),
            (f"R1 s{s}", "ThresholdOptimizer (TPR parity, fitted on val_a)", base["p"], pred_to),
            (f"R6 s{s}", "sex x age reweighting", rw["p"], pred_rw),
        ):
            gap = max_tpr_gap(y, pred, f, m)
            row = {"model": label, "mitigation": mit, "macro_auroc": macro_auroc(y, p), "max_tpr_gap_FM": gap}
            if mit != "none (val_a thresholds)":
                drop = 1 - gap / g0 if g0 > 0 else np.nan
                auc_drop = macro_auroc(y, base["p"]) - row["macro_auroc"]
                row |= {
                    "tpr_gap_rel_drop": drop,
                    "macro_auroc_drop": auc_drop,
                    "P8.3_success_this_seed": bool(
                        drop >= c3["min_rel_drop_max_tpr_gap"] and auc_drop <= c3["max_macro_auroc_drop"]
                    ),
                }
            summ.append(row)
            longs.append(long_table(label, mit, y, p, pred, grp, classes))
    return pd.DataFrame(summ), pd.concat(longs, ignore_index=True)


def _with_seed_summary(df: pd.DataFrame, prefix: str, cols: list[str]) -> pd.DataFrame:
    sel = df[df["model"].str.startswith(prefix)]
    summary = {"model": f"{prefix} mean +/- sd (3 seeds)", "mitigation": "summary"}
    for c in cols:
        summary[c] = f"{sel[c].mean():.4f} +/- {sel[c].std(ddof=1):.4f}"
    return pd.concat([df, pd.DataFrame([summary])], ignore_index=True)


__all__ = ["lead_reduction_roar", "fairness_reweight", "fairness_postprocessing", "noise_tables"]
