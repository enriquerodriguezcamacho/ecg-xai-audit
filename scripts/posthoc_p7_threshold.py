"""EXPLORATORY, not pre-registered (D-053): sensitivity of the P7 verdicts to the P7.1 rho = 0 bound.

uv run python scripts/posthoc_p7_threshold.py [--bound 0.2]

Recomputes P7.1 and P7.2 exactly as the frozen evaluation does (same per-sample reliance tables of the fold-10 probe
set in results/reliance_m14, same val_a population CD AUROC changes in results/reliance/<run>/population.json, same
``p7_verdicts`` / ``p7_pooled`` and patient-bootstrap CIs), with only the rho = 0 bound on the median abs(dlogit)
replaced by ``--bound``. Writes results/posthoc/p7_threshold_<bound>.csv (seed-level P7.1, pooled P7.1, and the pooled
P7.2 verdict per method, next to the pre-registered ones). The pre-registered verdict does not change. Refuses to
run unless the unlock flag and results/final exist.
"""

import argparse
import copy
import json
from pathlib import Path

import pandas as pd

from ecgxai.data import REPO_ROOT
from ecgxai.xai_eval.criteria import load_prereg
from ecgxai.xai_eval.reliance import p7_pooled, p7_verdicts, summarize_rho
from ecgxai.xai_eval.stats import median_ci

RES = REPO_ROOT / "results"
SHA = "597f401"
RHOS = (0.0, 0.5, 0.9)


def check_gate(res: Path = RES) -> None:
    if not (res / "FINAL_EVAL_UNLOCKED").is_file() or not (res / "final" / "MANIFEST.json").is_file():
        raise SystemExit("only after the unlock and once results/final exists (D-053)")


def with_bound(prereg: dict, bound: float) -> dict:
    """A copy of the pre-registration with only the P7.1 rho = 0 median abs(dlogit) bound replaced."""
    pr = copy.deepcopy(prereg)
    pr["criteria"]["P7.1"]["rho0_max_median_abs_dlogit"] = float(bound)
    return pr


def verdicts(per_seed: dict, pr: dict) -> dict:
    """Seed-level verdicts and their D-036 pooled combination for per-seed {rho: summary} dicts."""
    v = {s: p7_verdicts(rs, pr) for s, rs in per_seed.items()}
    return {"per_seed": v, "pooled": p7_pooled(v)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bound", type=float, default=0.2)
    a = ap.parse_args()
    check_gate()
    pr = load_prereg()
    p0 = pr["P0"]
    ci = lambda v, p: median_ci(v, p, p0["bootstrap_n"], p0["bootstrap_seed"], p0["ci_level"])  # noqa: E731
    split = sorted(p.stem for p in (RES / "reliance_m14").rglob("*.parquet"))[0]
    per_seed = {}
    for s in (0, 1):
        rho_sum = {}
        for r in RHOS:
            run = f"resnet1d_wang_superdiag_artifact_rho{r}_s{s}_{SHA}"
            df = pd.read_parquet(RES / "reliance_m14" / run / f"{split}.parquet").assign(seed=s)
            pop = json.loads((RES / "reliance" / run / "population.json").read_text())
            rho_sum[r] = summarize_rho(df, pop["cd_auroc_change"], ci)
        per_seed[s] = rho_sum
    rows = []
    for label, prx in (("pre-registered 0.1", pr), (f"exploratory {a.bound}", with_bound(pr, a.bound))):
        v = verdicts(per_seed, prx)
        row = {"bound": label}
        row |= {f"P7.1_seed{s}": v["per_seed"][s]["P7.1_valid"] for s in (0, 1)}
        row["P7.1_pooled"] = v["pooled"]["P7.1_valid"]
        for m, d in v["pooled"].items():
            if isinstance(d, dict) and "P7.2" in d:
                row[f"P7.2_{m}"] = d["P7.2"]
                row |= {f"P7.2_{m}_seed{k}": d["per_seed"][k]["P7.2"] for k in d["per_seed"]}
        rows.append(row)
    out = pd.DataFrame(rows)
    (RES / "posthoc").mkdir(exist_ok=True)
    f = RES / "posthoc" / f"p7_threshold_{a.bound}.csv"
    out.to_csv(f, index=False)
    print(out.T.to_string())
    print(f"[posthoc_p7_threshold] -> {f.relative_to(REPO_ROOT)} (exploratory, D-053)")


if __name__ == "__main__":
    main()
