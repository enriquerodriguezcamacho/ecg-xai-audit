"""Select the default IG baseline by the pre-declared rule D-030 (+ D-032 robustness) from the core battery.

uv run python scripts/select_ig_baseline.py [--battery results/xai_eval/<R1 s0>/probe_val]
Writes <battery>/ig_baseline_selection.json and prints the winner (used by `make global IG_BASELINE=...`).
Refuses a partial (--n) battery. probe_val only; the fold-10 probe sets are never used for this choice.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from ecgxai.data import REPO_ROOT
from ecgxai.xai_eval.ig_selection import selection_with_robustness


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    run = (REPO_ROOT / "results" / "main_run.txt").read_text().strip()
    ap.add_argument("--battery", type=Path, default=REPO_ROOT / "results" / "xai_eval" / run / "probe_val")
    a = ap.parse_args()
    info = json.loads((a.battery / "verdicts.json").read_text())
    if info["partial"] or info["split"] != "probe_val":
        raise SystemExit("selection needs the full probe_val battery (not a --n smoke, never the fold-10 probes)")
    res = selection_with_robustness(pd.read_csv(a.battery / "summary.csv"), info["verdicts"])
    res |= {"battery": str(a.battery), "battery_runtime": info.get("runtime")}
    (a.battery / "ig_baseline_selection.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(
        json.dumps(
            {
                "winner": res["main"]["winner"],
                "passes_P3.6": res["main"].get("passes_P3.6"),
                "winner_changes_with_mean_only": res["winner_changes_with_mean_only"],
            }
        )
    )


if __name__ == "__main__":
    main()
