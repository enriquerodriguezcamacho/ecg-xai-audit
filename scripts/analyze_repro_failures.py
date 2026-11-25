"""Complementary, NOT pre-registered analysis (D-042) of the stored maps that fail the D-035 CPU-vs-GPU tolerance.

uv run python scripts/analyze_repro_failures.py

Reads results/repro/cpu_vs_gpu.json (written by import_dgx.py), compares each failing run x method between the
laptop CPU store (results/xai_cpu) and the official GPU store (results/xai) and writes
results/repro/cpu_vs_gpu_failures.csv (one row per map) and .json (with the per-sample arrays). The tolerance itself is
not changed; this only describes what the differences look like.
"""

import json

import numpy as np
import pandas as pd

from ecgxai.data import REPO_ROOT
from ecgxai.xai.store import AttributionStore
from ecgxai.xai_eval.repro import failure_detail

RES = REPO_ROOT / "results"


def main() -> None:
    rep = json.loads((RES / "repro" / "cpu_vs_gpu.json").read_text())
    cpu, gpu = AttributionStore(RES / "xai_cpu"), AttributionStore(RES / "xai")
    rows, full = [], {}
    for a in rep["attributions"]:
        if a["reproducible"]:
            continue
        zc, zg = cpu.get(a["run"], a["method"], a["split"]), gpu.get(a["run"], a["method"], a["split"])
        d = failure_detail(zc["group_time"], zg["group_time"])
        per = d.pop("per_sample")
        rows.append(
            {
                "run": a["run"],
                "method": a["method"],
                "split": a["split"],
                "n": a["n"],
                "p99_rel_diff": a["p99_rel_diff"],
                "tolerance": a["tolerance"],
                **d,
            }
        )
        full[f"{a['run']}|{a['method']}"] = {k: np.asarray(v).tolist() for k, v in per.items()}
    df = pd.DataFrame(rows)
    df.to_csv(RES / "repro" / "cpu_vs_gpu_failures.csv", index=False)
    (RES / "repro" / "cpu_vs_gpu_failures.json").write_text(json.dumps(full) + "\n")
    cols = [
        "run",
        "method",
        "p99_rel_diff",
        "median_spearman",
        "min_spearman",
        "median_top_overlap",
        "min_top_overlap",
        "median_share_near_zero_among_differing",
        "median_share_near_zero_overall",
    ]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
