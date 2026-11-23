"""Build report tables (docs/FIGURES.md) into results/tables/: CSV + Markdown, development versions (val_a / probe_val).

uv run python scripts/make_tables.py --table T1 --runs <run_id>,<run_id>,... [--roles R1:s0=<run_id>,...]
uv run python scripts/make_tables.py --table T2 [--run <main run>]          (reads results/xai_eval/<run>/probe_val)
uv run python scripts/make_tables.py --all                                  (T1 from the GPU runs listed in
                                                                             results/t1_runs.txt, T2 for main_run)
"""

import argparse
import json

import pandas as pd

from ecgxai.data import REPO_ROOT
from ecgxai.viz.tables import t1, t1_rows_from_runs, t2, to_markdown
from ecgxai.xai.registry import METHOD_SETS
from ecgxai.xai_eval.criteria import load_prereg

RES = REPO_ROOT / "results"
OUT = RES / "tables"


def _write(df: pd.DataFrame, name: str, title: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / f"{name}.md").write_text(to_markdown(df, title))
    print(f"[tables] {name}: {len(df)} rows -> {(OUT / name).relative_to(REPO_ROOT)}.csv/.md")


def make_t1(runs: list[str], roles: dict[str, str]) -> None:
    dirs = [RES / "runs" / r for r in runs]
    missing = [d.name for d in dirs if not (d / "metrics_val.json").is_file()]
    if missing:
        raise SystemExit(f"runs without metrics_val.json: {missing}")
    gb = RES / "glassbox" / "val_a_metrics.csv"
    glass = pd.read_csv(gb) if gb.is_file() else None
    df = t1(t1_rows_from_runs(dirs, roles), glass)
    _write(
        df,
        "T1_dev",
        "T1 (development, val_a): model performance with patient-bootstrap 95 % CIs"
        + ("" if glass is not None else " — glass-box baselines missing (results/glassbox not built)"),
    )


def make_t2(run: str) -> None:
    v = RES / "xai_eval" / run / "probe_val" / "verdicts.json"
    if not v.is_file():
        raise SystemExit(f"{v} missing: run make xai-eval SPLIT=probe_val SUITE=core first")
    info = json.loads(v.read_text())
    if info["partial"]:
        raise SystemExit("verdicts come from a partial (--n) run; T2 needs the full probe_val")
    methods = [m for m in METHOD_SETS["course"] + METHOD_SETS["controls"] if m in info["methods"]]
    _write(
        t2(info["verdicts"], load_prereg(), methods), "T2_dev", f"T2 (development, probe_val, {run}): trust scorecard"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--table", choices=("T1", "T2"))
    g.add_argument("--all", action="store_true")
    ap.add_argument("--runs", type=lambda s: [x for x in s.split(",") if x])
    ap.add_argument("--roles", type=lambda s: dict(kv.split("=", 1)[::-1] for kv in s.split(",") if kv), default={})
    ap.add_argument("--run")
    a = ap.parse_args()
    main_run = (RES / "main_run.txt").read_text().strip() if (RES / "main_run.txt").is_file() else None
    if a.all or a.table == "T1":
        runs = a.runs or ((RES / "t1_runs.txt").read_text().split() if (RES / "t1_runs.txt").is_file() else None)
        if not runs:
            raise SystemExit("T1 needs --runs or results/t1_runs.txt")
        make_t1(runs, a.roles)
    if a.all or a.table == "T2":
        run = a.run or main_run
        if not run:
            raise SystemExit("T2 needs --run or results/main_run.txt")
        make_t2(run)


if __name__ == "__main__":
    main()
