"""Build report tables (docs/FIGURES.md) into results/tables/: CSV + Markdown, development versions (val_a / probe_val).

uv run python scripts/make_tables.py --table T1 --runs <run_id>,<run_id>,... [--roles R1:s0=<run_id>,...]
uv run python scripts/make_tables.py --table T2 [--run <main run>]          (reads results/xai_eval/<run>/probe_val)
uv run python scripts/make_tables.py --table T3|T4|T5|T6                     (compact view of the development
                                                                             intervention tables, results/interventions)
uv run python scripts/make_tables.py --final                                (T1-T6 from results/final, M14)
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
    print(f"[tables] {name}: {len(df)} rows -> {OUT / name}.csv/.md")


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
    v2 = RES / "xai_eval_v2" / run / "probe_val" / "summary.csv"  # Q6 battery (with infill), when imported
    src = v2 if v2.is_file() else v.with_name("summary.csv")
    _write(
        p31_n_table(pd.read_csv(src)),
        "T2_P31n_dev",
        f"P3.1 valid / excluded samples per strategy ({src.parent.parent.parent.name}, development)",
    )


P31_RULE = (
    "SPEC §9: samples with abs(f(x) - f(b)) < 0.1 are excluded for every method and the random floor, and counted"
)


def p31_n_table(summary: pd.DataFrame) -> pd.DataFrame:
    """(mode, strategy, n_valid, n_excluded) of the P3.1 rows of a battery summary, with the exclusion rule."""
    q = summary[summary.check.isin(["P3.1_deletion", "P3.1_insertion"])].drop_duplicates(["check", "strategy"])
    out = q.assign(mode=q.check.str.replace("P3.1_", "", regex=False))[["mode", "strategy", "n", "n_nan"]]
    out = out.rename(columns={"n": "n_valid", "n_nan": "n_excluded"}).astype({"n_valid": int, "n_excluded": int})
    return out.assign(rule=P31_RULE).reset_index(drop=True)


# compact report views of the intervention tables (scripts/run_dev_intervention_tables.py, run_intervention.py)
INTERVENTION_TABLES = {
    "T3": (
        ["lead_reduction_roar"],
        [
            "k",
            "selection",
            "leads",
            "seeds",
            "macro_auroc",
            "ci_low",
            "ci_high",
            "pct_of_12lead",
            "delta_vs_random",
            "delta_ci_low",
            "delta_ci_high",
            "P8.1_xai_beats_random",
            "delta_vs_clinical",
            "P8.1_xai_matches_clinical",
            "P8.2_equivalent",
        ],
        "T3 (development, val_a): lead reduction (ROAR retraining)",
    ),
    "T4": (
        ["fairness_reweight"],
        [
            "model",
            "mitigation",
            "macro_auroc",
            "auroc_F",
            "auroc_M",
            "auroc_ge80",
            "auroc_lt60",
            "max_tpr_gap_FM",
            "max_eod",
            "tpr_gap_rel_drop",
            "P8.3_success_this_seed",
            "mean_rel_tpr_gap_drop",
            "drop_ci_low",
            "drop_ci_high",
            "P8.3_success_pooled_D033",
        ],
        "T4 (development, val_a): fairness before / after reweighting (D-033 pooled row last)",
    ),
    "T5": (
        ["noise_aug", "bandpass"],
        [
            "model",
            "subset",
            "n",
            "macro_auroc",
            "ci_low",
            "ci_high",
            "noisy_delta",
            "clean_auroc_drop",
            "P8.4_success_this_seed",
            "mean_noisy_gain",
            "gain_ci_low",
            "gain_ci_high",
            "P8.4_success_pooled_D033",
        ],
        "T5 (development, val_a): noise robustness (R7 augmentation, R8 band-pass) before / after",
    ),
    "T6": (
        ["conformal"],
        [
            "model",
            "split",
            "ece_before",
            "ece_after",
            "classes_ece_improved",
            "brier",
            "target_recall",
            "empirical_recall",
            "mean_set_size",
            "set_size_F",
            "set_size_M",
        ],
        "T6 (development): calibration and conformal risk control"
        " (CRC calibrated on the conformal half of fold 9, evaluated on val_a)",
    ),
}


def make_intervention_table(name: str) -> None:
    dirs, cols, title = INTERVENTION_TABLES[name]
    frames = []
    for d in dirs:
        f = RES / "interventions" / d / "table_val_dev.csv"
        if not f.is_file():
            raise SystemExit(f"{f} missing: run the {d} intervention first")
        df = pd.read_csv(f)
        if len(dirs) > 1:
            df.insert(0, "intervention", d)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    keep = (["intervention"] if len(dirs) > 1 else []) + [c for c in cols if c in df.columns]
    _write(df[keep], f"{name}_dev", title)


FINAL = RES / "final"
FINAL_SOURCES = {  # T<k>_final from results/final only (M14); columns as the development views
    "T3": ["lead_reduction_roar", "lead_reduction_kar"],
    "T4": ["fairness_reweight", "fairness_threshold_optimizer"],
    "T5": ["noise_aug", "bandpass"],
    "T6": ["conformal"],
}


def make_final_tables() -> None:
    """T1-T6 from results/final (written once by the frozen final evaluation); nothing else is read."""
    if not (FINAL / "MANIFEST.json").is_file():
        raise SystemExit(f"{FINAL}/MANIFEST.json missing: the frozen final evaluation has not run")
    _write(pd.read_csv(FINAL / "model_metrics.csv"), "T1_final", "T1 (fold 10, frozen): model performance")
    sc = json.loads((FINAL / "scorecard_inputs.json").read_text())
    methods = [m for m in METHOD_SETS["course"] + METHOD_SETS["controls"] if m in sc["verdicts"]]
    _write(t2(sc["verdicts"], load_prereg(), methods), "T2_final", "T2 (fold-10 probe set, frozen): trust scorecard")
    main_run = (RES / "main_run.txt").read_text().strip()
    m14 = sorted((RES / "xai_eval_m14" / main_run).glob("*/summary.csv"))  # the single fold-10 probe-set battery
    if len(m14) != 1:
        raise SystemExit(f"expected one fold-10 probe-set battery under results/xai_eval_m14/{main_run}, found {m14}")
    _write(p31_n_table(pd.read_csv(m14[0])), "T2_P31n_final", "P3.1 valid / excluded samples per strategy (fold 10)")
    for name, files in FINAL_SOURCES.items():
        frames = [pd.read_csv(FINAL / f"{f}.csv").assign(source=f) for f in files]
        df = pd.concat(frames, ignore_index=True)
        cols = INTERVENTION_TABLES[name][1]
        keep = ["source"] + [c for c in dict.fromkeys(cols + ["eval", "macro_auprc", "p_value"]) if c in df.columns]
        title = INTERVENTION_TABLES[name][2].replace("(development, val_a)", "(fold 10, frozen)")
        title = title.replace("(development)", "(fold 10, frozen)")
        title = title.replace("evaluated on val_a", "evaluated on fold 10")
        _write(df[keep], f"{name}_final", title)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--table", choices=("T1", "T2", *INTERVENTION_TABLES))
    g.add_argument("--all", action="store_true")
    g.add_argument("--final", action="store_true", help="T1-T6 from results/final only (after M14)")
    ap.add_argument("--runs", type=lambda s: [x for x in s.split(",") if x])
    ap.add_argument("--roles", type=lambda s: dict(kv.split("=", 1)[::-1] for kv in s.split(",") if kv), default={})
    ap.add_argument("--run")
    a = ap.parse_args()
    if a.final:
        make_final_tables()
        return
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
    for name in INTERVENTION_TABLES:
        if a.table == name or (a.all and (RES / "interventions" / INTERVENTION_TABLES[name][0][0]).is_dir()):
            make_intervention_table(name)


if __name__ == "__main__":
    main()
