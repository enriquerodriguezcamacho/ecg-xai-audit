"""Interventions (SPEC §11). Development tables only; fold-10 versions are written by the frozen final evaluation.

uv run python scripts/run_intervention.py --name conformal [--run <run_id>]   (default run: results/main_run.txt)
Implemented: conformal (temperature + CRC, SPEC §11.4). Other names are added with their milestones.
"""

import argparse
import json

import numpy as np
import pandas as pd

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta
from ecgxai.interventions.calibration_conformal import run
from ecgxai.xai_eval.criteria import load_prereg

OUT = REPO_ROOT / "results" / "interventions"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, choices=("conformal",))
    ap.add_argument("--run")
    a = ap.parse_args()
    run_id = a.run or (REPO_ROOT / "results" / "main_run.txt").read_text().strip()
    target = load_prereg()["criteria"]["P8.5"]["recall_target"]
    row, top, res = run(REPO_ROOT / "results" / "runs" / run_id, load_meta(), target)
    d = OUT / "conformal"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(d / "table_val_dev.csv", index=False)
    top.to_csv(d / "largest_sets_val_dev.csv", index=False)
    (d / "temperature.json").write_text(
        json.dumps(
            {
                "run": run_id,
                "temperature": np.asarray(res["temperature"]).tolist(),
                "ece_before": res["ece_before"].tolist(),
                "ece_after": res["ece_after"].tolist(),
            },
            indent=1,
        )
        + "\n"
    )
    print(json.dumps(row, indent=1))


if __name__ == "__main__":
    main()
