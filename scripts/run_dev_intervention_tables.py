"""Development (val_a) before/after tables of the retraining interventions from the imported GPU runs (sha 597f401).

uv run python scripts/run_dev_intervention_tables.py --sha 597f401

Writes results/interventions/<name>/table_val_dev.csv for name in lead_reduction_roar (R5 + k=8 + 12-lead R1 s0;
P8.2; clinical vs random per k), fairness_reweight (R6 vs R1, matched seeds; P8.3 per seed), noise_aug (R7 vs R1 on
the clean / noisy / paced subsets; P8.4 per seed) and bandpass (R8 vs R1, level 2). val_a only; thresholds and TPRs
are in-sample development numbers. PREREGISTRATION does not say how P8.3 / P8.4 combine seeds, so they are reported
per seed pair plus mean +/- sd, and with the D-033 pooled verdict (seed mean + one pooled patient-bootstrap CI;
fixed after the per-seed results, so it cannot change them). XAI-ranked ROAR subsets (P8.1) come from the lead
ranking (Q3/Q4); subsets identical to a clinical one reuse that run. Table logic: ecgxai.interventions.tables.
"""

import argparse
import json

import numpy as np
import pandas as pd

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta
from ecgxai.interventions.tables import fairness_postprocessing, fairness_reweight, lead_reduction_roar, noise_tables
from ecgxai.xai_eval.criteria import load_prereg

RUNS, OUT = REPO_ROOT / "results" / "runs", REPO_ROOT / "results" / "interventions"


def load(run: str) -> dict:
    z = np.load(RUNS / run / "preds_val_a.npz")
    p = 1 / (1 + np.exp(-z["logits"]))
    r = json.loads((RUNS / run / "run.json").read_text())
    return {
        "run": run,
        "ids": z["ids"],
        "y": z["y"].astype(int),
        "p": p,
        "n_params": r["n_params"],
        "leads": r.get("leads", "all"),
        "patients": META.loc[z["ids"], "patient_id"].to_numpy(),
        "classes": [str(c) for c in z["classes"]],
    }


def xai_runs() -> dict[int, str]:
    """k -> run_id of the XAI-ranked ROAR subset (identical subsets reuse the clinical run)."""
    ident = REPO_ROOT / "configs" / "train" / "grid" / "queues" / "r5_xai_identical.json"
    same = json.loads(ident.read_text()) if ident.is_file() else {}
    out = {}
    for k in (1, 2, 3, 6):
        name = f"resnet1d_wang_superdiag_leads_xai_k{k}"
        if name in same:
            out[k] = f"{same[name]['equals']}_s0_{SHA}"
        else:
            hits = sorted(RUNS.glob(f"{name}_s0_*"))
            if hits:
                out[k] = hits[0].name
    return out


def main() -> None:
    global META, SHA
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sha", required=True)
    a = ap.parse_args()
    pr = load_prereg()
    nb, seed = pr["P0"]["bootstrap_n"], pr["P0"]["bootstrap_seed"]
    META, SHA = load_meta(), a.sha
    rid = lambda name, s: f"{name}_s{s}_{a.sha}"  # noqa: E731
    _write(
        lead_reduction_roar(load, rid, rid("resnet1d_wang_superdiag", 0), pr, xai_runs(), nb, seed),
        "lead_reduction_roar",
    )
    _write(fairness_reweight(load, load, rid, META, pr, nb, seed), "fairness_reweight")
    summ, long = fairness_postprocessing(load, load, rid, META, pr)  # in-sample on val_a (development)
    _write(summ, "fairness_threshold_optimizer")
    _write(long, "fairness_long")
    for name, df in noise_tables(load, rid, META, pr, nb, seed).items():
        _write(df, name)


def _write(df: pd.DataFrame, name: str) -> None:
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "table_val_dev.csv", index=False)
    print(f"[interventions] {name}: {len(df)} rows -> {(d / 'table_val_dev.csv').relative_to(REPO_ROOT)}")


META, SHA = None, None

if __name__ == "__main__":
    main()
