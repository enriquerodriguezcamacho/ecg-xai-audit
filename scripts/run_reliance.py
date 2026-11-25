"""Salience-vs-reliance control (SPEC §10, PREREGISTRATION P7) on the six R9 models, probe_val (development).

uv run python scripts/run_reliance.py --sha 597f401 [--methods course] [--device cuda] [--n N]

For every R9 run (rho in {0, 0.5, 0.9} x seeds 0-1): the probe_val records with and without the LL spike (same R
peaks), per-sample artefact coverage ratio of each method's CD map on the artefact version, dlogit_CD by direct
intervention, and the population CD / macro AUROC change on val_a (stored logits with the training artefact
assignment vs the same records without artefact). Writes results/reliance/<run>/probe_val.parquet (resumes: a run with
a file is skipped), results/reliance/summary.json (per rho x seed numbers; per-seed P7 verdicts and their
D-036 conjunctive combination). Every file records the runtime (sha, torch, CUDA, GPU, device).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta, load_segments, load_signals, rows_of
from ecgxai.data.dataset import ECGDataset
from ecgxai.eval.metrics import macro_auroc, per_class_auroc
from ecgxai.models.io import load_run
from ecgxai.train.loop import predict
from ecgxai.utils import resolve_device, runtime_info
from ecgxai.xai.context import build_context, train_stats
from ecgxai.xai.registry import EXPLAINERS, check_split_allowed, resolve_methods
from ecgxai.xai_eval.criteria import load_prereg
from ecgxai.xai_eval.reliance import (
    artefact_coverage_ratio,
    artefact_versions,
    dlogit,
    p7_pooled,
    p7_verdicts,
    summarize_rho,
)
from ecgxai.xai_eval.stats import median_ci

OUT = REPO_ROOT / "results" / "reliance"
RHOS = (0.0, 0.5, 0.9)
BATCH = 16


def per_run(
    run: str, methods: list[str], device: torch.device, n: int | None, meta, sig, segs, stats, split: str = "probe_val"
) -> pd.DataFrame:
    cfg = yaml.safe_load((REPO_ROOT / "results" / "runs" / run / "config.yaml").read_text())["artifact"]
    model, classes = load_run(run)
    model = model.to(device)
    cd = classes.index(cfg["target"])
    check_split_allowed(run, split)  # fold-10 probe sets only for frozen run_ids (M14)
    probes = json.loads((REPO_ROOT / "results" / "probe_ids.json").read_text())[split]
    ids = np.array([int(i) for i, _ in probes])[:n]
    rows = rows_of(meta, ids)
    x = np.asarray(sig[rows], dtype=np.float32)
    rp = [segs["rpeaks"][r] for r in rows]
    xa, mask = artefact_versions(x, rp, cfg["amp_mv"], cfg["electrode"], cfg["offset_ms"])
    xt, xat = torch.from_numpy(x).to(device), torch.from_numpy(xa).to(device)
    dl = dlogit(model, xt, xat, cd)
    pats = meta.loc[ids, "patient_id"].to_numpy()
    out = []
    for m in methods:
        crs = []
        for k in range(0, len(ids), BATCH):
            ctx = build_context(ids[k : k + BATCH], rows[k : k + BATCH], model, stats, segs["rpeaks"], 0)
            t = torch.full((len(ids[k : k + BATCH]),), cd, dtype=torch.long, device=device)
            e = EXPLAINERS[m](model, xat[k : k + BATCH], t, ctx)
            crs.append(artefact_coverage_ratio(e.group_time, mask[k : k + BATCH]))
        out.append(
            pd.DataFrame(
                {
                    "run": run,
                    "rho": cfg["rho"],
                    "method": m,
                    "ecg_id": ids,
                    "patient_id": pats,
                    "cr": np.concatenate(crs),
                    "dlogit": dl,
                    "abs_dlogit": np.abs(dl),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def population_change(run: str, meta, device: torch.device) -> dict:
    """val_a CD and macro AUROC: stored logits (artefact assigned as in training) minus the same records clean."""
    d = REPO_ROOT / "results" / "runs" / run
    z = np.load(d / "preds_val_a.npz")
    model, classes = load_run(run)
    model = model.to(device)
    clean = predict(model, ECGDataset(z["ids"], z["y"].astype(np.float32), None, augment=None), device=str(device))
    cd = classes.index(yaml.safe_load((d / "config.yaml").read_text())["artifact"]["target"])
    y = z["y"].astype(int)
    p_art, p_clean = 1 / (1 + np.exp(-z["logits"])), 1 / (1 + np.exp(-clean))
    return {
        "cd_auroc_change": float(per_class_auroc(y, p_art)[cd] - per_class_auroc(y, p_clean)[cd]),
        "macro_auroc_change": float(macro_auroc(y, p_art) - macro_auroc(y, p_clean)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--methods", default="course")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--n", type=int, default=None, help="first n probe_val records (smoke; output marked partial)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument(
        "--split",
        default="probe_val",
        help="probe set (default probe_val); the M14 probe set only for frozen run_ids, and then the per-sample table"
        " only: population AUROC changes and P7 verdicts on fold 10 belong to the frozen final evaluation",
    )
    a = ap.parse_args()
    dev_split = a.split == "probe_val"
    device = resolve_device(a.device)
    methods = resolve_methods(a.methods)
    meta, sig, segs, stats = load_meta(), load_signals(), load_segments(), train_stats()
    pr = load_prereg()
    p0 = pr["P0"]
    ci = lambda v, p: median_ci(v, p, p0["bootstrap_n"], p0["bootstrap_seed"], p0["ci_level"])  # noqa: E731
    tables, pops = [], {}
    for rho in RHOS:
        for s in (0, 1):
            run = f"resnet1d_wang_superdiag_artifact_rho{rho}_s{s}_{a.sha}"
            f = a.out / run / (f"{a.split}.parquet" if a.n is None else f"{a.split}_n{a.n}.parquet")
            if f.is_file():
                df = pd.read_parquet(f)
            else:
                df = per_run(run, methods, device, a.n, meta, sig, segs, stats, a.split)
                f.parent.mkdir(parents=True, exist_ok=True)
                df.to_parquet(f, index=False)
            df["seed"] = s
            tables.append(df)
            pf = f.with_name("population.json")  # cached too, so a resumed run skips it
            if not dev_split:
                pops[run] = {"cd_auroc_change": float("nan"), "macro_auroc_change": float("nan")}
            elif pf.is_file():
                pops[run] = json.loads(pf.read_text())
            else:
                pops[run] = population_change(run, meta, device)
                pf.write_text(json.dumps(pops[run]) + "\n")
            print(
                f"[reliance] {run}: median |dlogit| {df.drop_duplicates('ecg_id')['abs_dlogit'].median():.3f}, "
                f"CD AUROC change {pops[run]['cd_auroc_change']:+.4f}",
                flush=True,
            )
    all_df = pd.concat(tables, ignore_index=True)
    per_seed = {
        f"rho{r}_s{s}": summarize_rho(
            all_df[(all_df.rho == r) & (all_df.seed == s)],
            pops[f"resnet1d_wang_superdiag_artifact_rho{r}_s{s}_{a.sha}"]["cd_auroc_change"],
            ci,
        )
        for r in RHOS
        for s in (0, 1)
    }
    summary = {
        "runtime": runtime_info(a.device),
        "partial": a.n is not None,
        "population": pops,
        "per_seed": {k: {kk: vv for kk, vv in v.items() if kk != "pairs"} for k, v in per_seed.items()},
    }
    if not dev_split:
        summary["P7"] = "per-sample table only; population change and P7 verdicts in the frozen final evaluation"
    elif a.n is None:
        seeds_v = {s: p7_verdicts({r: per_seed[f"rho{r}_s{s}"] for r in RHOS}, pr) for s in (0, 1)}
        summary["P7_per_seed"] = seeds_v
        summary["P7"] = p7_pooled(seeds_v)  # D-036 conjunctive
    else:
        summary["P7"] = "partial run (--n): no verdict"
    a.out.mkdir(parents=True, exist_ok=True)
    name = ("summary.json" if dev_split else f"summary_{a.split}.json") if a.n is None else f"summary_n{a.n}.json"
    (a.out / name).write_text(
        json.dumps(summary, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n"
    )
    print(f"[reliance] -> {a.out / name}")


if __name__ == "__main__":
    main()
