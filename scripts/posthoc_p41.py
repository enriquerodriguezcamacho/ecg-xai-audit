"""EXPLORATORY, not pre-registered (D-045): average sensitivity under electrode noise (P4.1) normalised by the `input`
control of the same model and split, so methods can be ranked although every one passes the pre-registered bound.

uv run python scripts/posthoc_p41.py --battery results/xai_eval_v2/<R1 s0>/probe_val          (development, Q6)
uv run python scripts/posthoc_p41.py --battery results/xai_eval_m14/<R1 s0>/<fold-10 probe set>  (after the unlock)

Statistic per method: median(average sensitivity of the method) / median(average sensitivity of `input`) over the
records both have, with a patient-bootstrap 95 % CI that resamples numerator and denominator together (P0 settings).
Reads only the battery's robustness.parquet; a battery on anything but the development probe set is read only if the
unlock flag and results/final exist. Writes <battery>/p41_vs_input.csv. The P4.1 verdict itself is never changed.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ecgxai.data import REPO_ROOT
from ecgxai.xai_eval.criteria import load_prereg
from ecgxai.xai_eval.stats import bootstrap_stat_ci

RES = REPO_ROOT / "results"
DEV_SPLIT = "probe_val"
REFERENCE = "input"


def check_gate(battery: Path, res: Path = RES) -> None:
    if battery.name == DEV_SPLIT:
        return
    if not (res / "FINAL_EVAL_UNLOCKED").is_file() or not (res / "final" / "MANIFEST.json").is_file():
        raise SystemExit(f"{battery}: only after the unlock and once results/final exists (D-045)")


def ratio_table(rob: pd.DataFrame, p0: dict) -> pd.DataFrame:
    """One row per method: median avg sensitivity, ratio to the input control with CI, median LLE (not ranked)."""
    w = rob.pivot_table(index=["ecg_id", "patient_id"], columns="method", values="avg_sensitivity").reset_index()
    if REFERENCE not in w:
        raise SystemExit("the battery has no `input` control in its robustness table")
    rows = []
    for m in [c for c in w.columns if c not in ("ecg_id", "patient_id", REFERENCE)]:
        d = w[["patient_id", m, REFERENCE]].dropna()
        num, den, pts = d[m].to_numpy(), d[REFERENCE].to_numpy(), d["patient_id"].to_numpy()
        point, lo, hi = bootstrap_stat_ci(
            lambda i, num=num, den=den: np.median(num[i]) / np.median(den[i]),
            len(d),
            pts,
            p0["bootstrap_n"],
            p0["bootstrap_seed"],
            p0["ci_level"],
        )
        rows.append(
            {
                "method": m,
                "n": int(len(d)),
                "median_avg_sensitivity": float(np.median(num)),
                "ratio_to_input": point,
                "ci_low": lo,
                "ci_high": hi,
                "median_lle": float(rob[rob.method == m]["lle"].median()),
            }
        )
    return pd.DataFrame(rows).sort_values("ratio_to_input").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--battery", type=Path, required=True, help="battery output dir holding robustness.parquet")
    a = ap.parse_args()
    check_gate(a.battery)
    t = ratio_table(pd.read_parquet(a.battery / "robustness.parquet"), load_prereg()["P0"])
    t.to_csv(a.battery / "p41_vs_input.csv", index=False)
    print(t.round(3).to_string(index=False))
    print(f"[posthoc_p41] -> {a.battery / 'p41_vs_input.csv'} (exploratory, D-045)")


if __name__ == "__main__":
    main()
