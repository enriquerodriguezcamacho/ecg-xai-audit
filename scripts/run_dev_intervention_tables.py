"""Development (val_a) before/after tables of the retraining interventions from the imported GPU runs (sha 597f401).

uv run python scripts/run_dev_intervention_tables.py --sha 597f401

Writes results/interventions/<name>/table_val_dev.csv for name in lead_reduction_roar (R5 + k=8 + 12-lead R1 s0;
P8.2; clinical vs random per k), fairness_reweight (R6 vs R1, matched seeds; P8.3 per seed), noise_aug (R7 vs R1 on
the clean / noisy / paced subsets; P8.4 per seed) and bandpass (R8 vs R1, level 2). val_a only; thresholds and TPRs
are in-sample development numbers. PREREGISTRATION does not say how P8.3 / P8.4 combine seeds, so they are reported
per seed pair plus mean +/- sd, and with the D-033 pooled verdict (seed mean + one pooled patient-bootstrap CI;
fixed after the per-seed results, so it cannot change them). XAI-chosen ROAR subsets
(P8.1 "XAI beats random") need the lead ranking and are not trained yet: those rows are absent by design.
"""

import argparse
import json

import numpy as np
import pandas as pd

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta
from ecgxai.interventions.dev_tables import (
    diff_vs_reference,
    fairness_summary,
    macro_ci,
    pooled_p83,
    pooled_p84,
    subset_auroc,
)
from ecgxai.xai_eval.criteria import load_prereg

RUNS, OUT = REPO_ROOT / "results" / "runs", REPO_ROOT / "results" / "interventions"


def load(run: str) -> dict:
    z = np.load(RUNS / run / "preds_val_a.npz")
    p = 1 / (1 + np.exp(-z["logits"]))
    r = json.loads((RUNS / run / "run.json").read_text())
    cfg_leads = r.get("leads", "all")
    return {"run": run, "ids": z["ids"], "y": z["y"].astype(int), "p": p, "n_params": r["n_params"], "leads": cfg_leads}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sha", required=True)
    a = ap.parse_args()
    pr = load_prereg()
    nb, seed = pr["P0"]["bootstrap_n"], pr["P0"]["bootstrap_seed"]
    meta = load_meta()
    rid = lambda name, s: f"{name}_s{s}_{a.sha}"  # noqa: E731
    R1 = [load(rid("resnet1d_wang_superdiag", s)) for s in range(5)]
    ids = R1[0]["ids"]
    for r in R1:
        assert np.array_equal(r["ids"], ids)
    pts = meta.loc[ids, "patient_id"].to_numpy()
    y = R1[0]["y"]

    # --- R5 ROAR (SPEC §11.1 columns; XAI rows pending) ---
    ref = R1[0]
    ref_auc = macro_ci(y, ref["p"], pts, nb, seed)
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
    for k in (1, 2, 3, 6):
        rand = [load(rid(f"resnet1d_wang_superdiag_leads_rand_k{k}_{j}", 0)) for j in (1, 2)]
        sets = ([("clinical", load(rid(f"resnet1d_wang_superdiag_leads_clin_k{k}", 0)))] if k <= 3 else []) + [
            (f"random_{j}", r) for j, r in zip((1, 2), rand, strict=True)
        ]
        for sel, r in sets:
            auc = macro_ci(y, r["p"], pts, nb, seed)
            row = {
                "k": k,
                "selection": sel,
                "leads": ",".join(r["leads"]),
                "eval": "roar",
                "seeds": 1,
                "macro_auroc": auc[0],
                "ci_low": auc[1],
                "ci_high": auc[2],
                "pct_of_12lead": 100 * auc[0] / ref_auc[0],
                "n_params": r["n_params"],
            }
            if sel == "clinical":  # clinical vs mean of the random subsets (paired); P8.1 compares XAI, pending
                d = diff_vs_reference(y, r["p"], [x["p"] for x in rand], pts, nb, seed)
                row |= {
                    "delta_vs_random": d["diff"],
                    "delta_ci_low": d["ci_low"],
                    "delta_ci_high": d["ci_high"],
                    "p_value": d["p_value"],
                }
            rows.append(row)
    k8 = load(rid("resnet1d_wang_superdiag_leads_k8", 0))
    auc = macro_ci(y, k8["p"], pts, nb, seed)
    d = diff_vs_reference(y, k8["p"], [ref["p"]], pts, nb, seed)
    tol = pr["criteria"]["P8.2"]["max_abs_diff"]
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
            "delta_vs_random": np.nan,
            "n_params": k8["n_params"],
            "delta_vs_12lead": d["diff"],
            "delta12_ci_low": d["ci_low"],
            "delta12_ci_high": d["ci_high"],
            "P8.2_equivalent": bool(abs(d["diff"]) < tol),
        }
    )
    _write(pd.DataFrame(rows), "lead_reduction_roar")

    # --- R6 reweighting: fairness summary (SPEC §11.2) and P8.3 per matched seed ---
    c3 = pr["criteria"]["P8.3"]
    rows = []
    for s in range(3):
        base, rw = R1[s], load(rid("resnet1d_wang_superdiag_reweight", s))
        fb, fr = fairness_summary(y, base["p"], ids, meta), fairness_summary(y, rw["p"], ids, meta)
        rows += [
            {"model": f"R1 s{s}", "mitigation": "none", **fb},
            {
                "model": f"R6 s{s}",
                "mitigation": "sex x age reweighting",
                **fr,
                "tpr_gap_rel_drop": 1 - fr["max_tpr_gap_FM"] / fb["max_tpr_gap_FM"],
                "macro_auroc_drop": fb["macro_auroc"] - fr["macro_auroc"],
                "P8.3_success_this_seed": bool(
                    1 - fr["max_tpr_gap_FM"] / fb["max_tpr_gap_FM"] >= c3["min_rel_drop_max_tpr_gap"]
                    and fb["macro_auroc"] - fr["macro_auroc"] <= c3["max_macro_auroc_drop"]
                ),
            },
        ]
    df = _with_seed_summary(
        pd.DataFrame(rows), "R6", ["tpr_gap_rel_drop", "macro_auroc_drop", "max_tpr_gap_FM", "macro_auroc"]
    )
    pairs = [(R1[s]["p"], load(rid("resnet1d_wang_superdiag_reweight", s))["p"]) for s in range(3)]
    pool = pooled_p83(y, pairs, ids, meta, pts, nb, seed)
    pool["P8.3_success_pooled_D033"] = bool(
        pool["mean_rel_tpr_gap_drop"] >= c3["min_rel_drop_max_tpr_gap"]
        and pool["drop_ci_low"] > 0
        and pool["mean_macro_auroc_drop"] <= c3["max_macro_auroc_drop"]
    )
    pooled = {"model": "R6 vs R1, 3 matched seeds (D-033 pooled)", "mitigation": "pooled", **pool}
    _write(pd.concat([df, pd.DataFrame([pooled])], ignore_index=True), "fairness_reweight")

    # --- R7 noise augmentation and R8 band-pass: clean / noisy / paced subsets (SPEC §11.3), P8.4 per seed ---
    q = meta.loc[ids, ["noisy", "paced"]].astype(bool)  # quality flags stored in the cache (M2, quality_flags)
    subsets = {
        "all": np.ones(len(ids), bool),
        "clean": ~(q["noisy"] | q["paced"]).to_numpy(),
        "noisy": q["noisy"].to_numpy(),
        "paced": q["paced"].to_numpy(),
    }
    c4 = pr["criteria"]["P8.4"]
    for name, grid in (
        ("noise_aug", "resnet1d_wang_superdiag_noiseaug"),
        ("bandpass", "resnet1d_wang_superdiag_bandpass"),
    ):
        rows = []
        for s in range(3):
            base, m = R1[s], load(rid(grid, s))
            for sub, mask in subsets.items():
                for label, r in ((f"R1 s{s}", base), (f"{'R7' if name == 'noise_aug' else 'R8'} s{s}", m)):
                    a_, lo, hi, n_ = subset_auroc(y, r["p"], mask, pts, nb, seed)
                    rows.append(
                        {"model": label, "subset": sub, "n": n_, "macro_auroc": a_, "ci_low": lo, "ci_high": hi}
                    )
            if name == "noise_aug":
                dn = diff_vs_reference(
                    y[subsets["noisy"]],
                    m["p"][subsets["noisy"]],
                    [base["p"][subsets["noisy"]]],
                    pts[subsets["noisy"]],
                    nb,
                    seed,
                )
                dc = (
                    macro_ci(y[subsets["clean"]], base["p"][subsets["clean"]], pts[subsets["clean"]], nb, seed)[0]
                    - macro_ci(y[subsets["clean"]], m["p"][subsets["clean"]], pts[subsets["clean"]], nb, seed)[0]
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
            pairs = [(R1[s]["p"], load(rid(grid, s))["p"]) for s in range(3)]
            pool = pooled_p84(y, pairs, subsets["noisy"], subsets["clean"], pts, nb, seed)
            pool["P8.4_success_pooled_D033"] = bool(
                pool["mean_noisy_gain"] > 0
                and pool["gain_ci_low"] > 0
                and pool["mean_clean_auroc_drop"] <= c4["max_clean_auroc_drop"]
            )
            rows.append({"model": "R7 vs R1, 3 matched seeds (D-033 pooled)", "subset": "P8.4 pooled", **pool})
        _write(pd.DataFrame(rows), name)


def _with_seed_summary(df: pd.DataFrame, prefix: str, cols: list[str]) -> pd.DataFrame:
    sel = df[df["model"].str.startswith(prefix)]
    summary = {"model": f"{prefix} mean +/- sd (3 seeds)", "mitigation": "summary"}
    for c in cols:
        summary[c] = f"{sel[c].mean():.4f} +/- {sel[c].std(ddof=1):.4f}"
    return pd.concat([df, pd.DataFrame([summary])], ignore_index=True)


def _write(df: pd.DataFrame, name: str) -> None:
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "table_val_dev.csv", index=False)
    print(f"[interventions] {name}: {len(df)} rows -> {(d / 'table_val_dev.csv').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
