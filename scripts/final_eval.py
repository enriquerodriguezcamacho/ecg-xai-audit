"""Frozen final evaluation (M14): the only entry point for fold-10 label metrics (SPEC §12, CLAUDE.md).

make final-eval        (the Makefile target checks results/FINAL_EVAL_UNLOCKED, created by the human)

Preconditions, checked before any data is loaded (``check_preconditions``):
- results/FINAL_EVAL_UNLOCKED exists (created by the human, never by Claude);
- results/frozen_models.yaml is byte-identical to docs/M14_frozen_models.yaml (the human-reviewed list);
- results/final/ does not exist: the evaluation runs once; to rerun it, results/final/ has to be deleted on purpose.
Everything is written to results/final.partial/ and renamed to results/final/ only after every section succeeded.

Forward passes only, nothing is fitted on fold 10: per-class thresholds, temperature, lead ranking and IG baseline stay
those chosen on val_a; the conformal controller stays calibrated on the conformal half of fold 9;
records get the evaluation transforms of their run (band-pass, segment removal) and never the R9 artefact.
Sections (results/final/):
- preds/<run_id>.npz       logits of every frozen CNN run and scores of every glass-box model
- model_metrics.csv        T1: macro AUROC (patient-bootstrap CI), AUPRC, Fmax, per-class AUROC; seed means (P1.2)
- lead_reduction_roar.csv  P8.1 (ROAR: XAI-ranked vs random, vs clinical) and P8.2 (k = 8 vs 12)
- lead_reduction_kar.csv   P8.1 (KAR: removed independent leads replaced by the train mean on R1 s0)
- fairness_reweight.csv    P8.3 per seed + D-033 pooled; noise_aug.csv / bandpass.csv: P8.4 per seed + pooled, with
                           the drift / static / burst subsets (D-041)
- fairness_threshold_optimizer.csv, fairness_long.csv   ThresholdOptimizer (fitted on val_a, applied unchanged) vs R6;
                           SPEC §11.2 long table by sex and age bin (D-041)
- conformal.csv            P8.5 / P8.6 (R1 s0)
- pfi.csv, wave_ablation.csv, group_wave_ablation.csv   global importance of R1 s0 on fold 10
- reliance.json / .csv     P7 per seed and D-036 pooled: per-sample terms on the fold-10 probe set (DGX), population
                           CD AUROC change on val_a as SPEC §10 defines it
- scorecard_inputs.json    DGX battery verdicts on the fold-10 probe set (with P4.1 and the infill strategy, D-039),
                           P2.3 from the post-unlock run (D-038) and P7 per method (T2 input)
- MANIFEST.json            git sha, run_ids, sha256 of every output, timestamps, runtime, sections
Every consumed input is checked first (``check_inputs``); a missing DGX output stops the run before anything is written.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from ecgxai.config import load_config
from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import PROCESSED, load_meta, load_segments, load_signals, rows_of
from ecgxai.data.dataset import ECGDataset
from ecgxai.data.normalization import Normalizer
from ecgxai.data.splits import make_splits
from ecgxai.eval.metrics import fmax, macro_auprc, per_class_auroc
from ecgxai.interventions.calibration_conformal import required_files as conformal_files
from ecgxai.interventions.calibration_conformal import run as conformal_run
from ecgxai.interventions.calibration_conformal import summary_row
from ecgxai.interventions.dev_tables import diff_vs_reference, macro_ci
from ecgxai.interventions.tables import (
    fairness_postprocessing,
    fairness_reweight,
    lead_reduction_roar,
    noise_tables,
)
from ecgxai.leads import INDEPENDENT
from ecgxai.models.io import load_run
from ecgxai.perturb import replace_u
from ecgxai.train.loop import _record_transforms, predict, targets
from ecgxai.utils import resolve_device, runtime_info
from ecgxai.xai.global_ import group_wave_ablation, grouped_pfi, wave_ablation_importance
from ecgxai.xai_eval.criteria import load_prereg
from ecgxai.xai_eval.reliance import p7_pooled, p7_verdicts, summarize_rho
from ecgxai.xai_eval.stats import median_ci

RHOS = (0.0, 0.5, 0.9)

RES = REPO_ROOT / "results"
FLAG, FROZEN, FROZEN_REF = (
    RES / "FINAL_EVAL_UNLOCKED",
    RES / "frozen_models.yaml",
    REPO_ROOT / "docs" / "M14_frozen_models.yaml",
)
FINAL, PARTIAL = RES / "final", RES / "final.partial"
EVAL_SPLIT = "test"  # fold 10
GLASSBOX = ("prevalence", "lr_age_sex", "lr_features", "ebm_features")
MAIN = "resnet1d_wang_superdiag_s0_597f401"
SHA = "597f401"
CLINICAL = {1: ["I"], 2: ["I", "II"], 3: ["I", "II", "V2"]}
CPU_TIMING_RECORDS = 256  # KAR cpu_ms_per_record measured on the first records of the evaluated set (D-040)


# ---------------------------------------------------------------- guards and output handling (tested on fakes)
def check_preconditions(flag: Path, frozen: Path, frozen_ref: Path, final: Path, partial: Path) -> list[str]:
    """Raise SystemExit unless the run is unlocked, the frozen list is the reviewed one and no result exists yet.

    Returns the frozen run_ids. A stale ``partial`` directory (an interrupted run) is refused too: it is inspected
    and deleted by the human, never silently reused."""
    if not flag.is_file():
        raise SystemExit(f"{flag} missing: the human creates it after reviewing {frozen}")
    if not frozen.is_file() or not frozen_ref.is_file() or frozen.read_bytes() != frozen_ref.read_bytes():
        raise SystemExit(f"{frozen} must exist and be byte-identical to {frozen_ref}")
    if final.exists():
        raise SystemExit(f"{final} exists: the final evaluation runs once (delete it on purpose to rerun)")
    if partial.exists():
        raise SystemExit(f"{partial} exists (interrupted run): inspect and delete it on purpose first")
    runs = (yaml.safe_load(frozen.read_text()) or {}).get("runs", [])
    if not runs:
        raise SystemExit(f"{frozen} lists no runs")
    return runs


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(partial: Path, runs: list[str], extra: dict) -> dict:
    files = {str(p.relative_to(partial)): sha256(p) for p in sorted(partial.rglob("*")) if p.is_file()}
    m = {"runs": runs, "files": files, **extra}
    (partial / "MANIFEST.json").write_text(json.dumps(m, indent=1, default=str) + "\n")
    return m


def publish(partial: Path, final: Path) -> None:
    """Atomic rename partial -> final; refuses to replace an existing final directory."""
    if final.exists():
        raise SystemExit(f"{final} appeared during the run; nothing replaced")
    partial.rename(final)


# ---------------------------------------------------------------- metrics and perturbations
def metrics_row(name: str, y: np.ndarray, p: np.ndarray, patients: np.ndarray, classes: list[str], nb: int, seed: int):
    """T1 row: macro AUROC with patient-bootstrap CI, macro AUPRC, Fmax, per-class AUROC; n stated."""
    auc, lo, hi = macro_ci(y, p, patients, nb, seed)
    pc = per_class_auroc(y, p)
    return {
        "model": name,
        "n": int(len(y)),
        "macro_auroc": auc,
        "ci_low": lo,
        "ci_high": hi,
        "macro_auprc": macro_auprc(y, p),
        "fmax": fmax(y, p),
        **{f"auroc_{c}": float(v) for c, v in zip(classes, pc, strict=True)},
    }


def kar_input(x: torch.Tensor, keep: list[str], mu: torch.Tensor) -> torch.Tensor:
    """(N, 12, T) with every independent lead NOT in ``keep`` replaced by its train mean (derived leads regenerated)."""
    mask = torch.zeros(x.shape[0], len(INDEPENDENT), x.shape[-1], dtype=torch.bool, device=x.device)
    for i, lead in enumerate(INDEPENDENT):
        if lead not in keep:
            mask[:, i] = True
    return replace_u(x, mask, "mean", train_mean_mv=mu)


@torch.no_grad()
def logits_of(model: torch.nn.Module, x: torch.Tensor, batch: int = 128) -> np.ndarray:
    model.eval()
    return torch.cat([model(x[k : k + batch]) for k in range(0, len(x), batch)]).cpu().numpy()


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def _json(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def check_inputs(paths: list[Path]) -> None:
    """Refuse to start (nothing written) if any consumed input is missing."""
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"missing inputs (nothing written): {missing}")


def required_inputs(runs: list[str], res: Path = RES) -> list[Path]:
    r9 = [r for r in runs if "_artifact_rho" in r]
    return [
        *(res / "runs" / r / "preds_val_a.npz" for r in runs),
        *conformal_files(res / "runs" / MAIN),
        res / "global" / "lead_ranking.json",
        REPO_ROOT / "configs/train/grid/queues/r5_xai_identical.json",
        *(res / "glassbox" / "models" / f"{n}.joblib" for n in GLASSBOX),
        res / "xai_eval_m14" / MAIN / "probe_test" / "verdicts.json",
        res / "xai_eval_m14_post" / MAIN / "probe_test" / "verdicts.json",  # P2.3 after the unlock (D-038)
        *(res / "reliance_m14" / r / "probe_test.parquet" for r in r9),
        *(res / "reliance" / r / "population.json" for r in r9),
    ]


def seed_summary_rows(rows: list[dict], c12: dict) -> list[dict]:
    """Mean +/- sd of macro AUROC over seeds (P1.2: R1 s0-2 against the benchmark reference range; also R1 s0-4,
    R3 s0-2, R2 s0-2), as extra T1 rows."""
    by = {r["model"]: r["macro_auroc"] for r in rows}
    out = []
    for label, prefix, seeds in (
        ("R1 seeds 0-2 (P1.2)", "resnet1d_wang_superdiag", c12["seeds"]),
        ("R1 seeds 0-4", "resnet1d_wang_superdiag", range(5)),
        ("R3 seeds 0-2", "xresnet1d50_superdiag", range(3)),
        ("R2 seeds 0-2", "resnet1d_wang_subdiag", range(3)),
    ):
        v = [by[k] for s in seeds if (k := f"{prefix}_s{s}_{SHA}") in by]
        if len(v) == len(list(seeds)):
            row = {"model": label, "n_seeds": len(v), "macro_auroc": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
            if "P1.2" in label:
                lo, hi = c12["test_reference_range"]
                row["P1.2_within_test_reference"] = bool(lo <= row["macro_auroc"] <= hi)
            out.append(row)
    return out


def kar_rows(predict_fn, ranking, rand, y, patients, c1: dict, nb: int, seed: int, cpu_ms_fn=None) -> list[dict]:
    """SPEC §11.1 KAR rows on one 12-lead model: 12-lead reference, per k the XAI-ranked, clinical and seeded random
    subsets with P8.1, and the k = 8 control (identical to the 12-lead model by construction, not evidence).
    ``predict_fn(keep) -> (N, C)`` probabilities with the other independent leads replaced by the train mean.
    cpu_ms_per_record (D-040): ``cpu_ms_fn(keep)`` (lead replacement + forward pass timed on the CPU, whatever device
    ``predict_fn`` uses); without it, the wall time of ``predict_fn`` per record."""
    ms: dict[tuple, float] = {}
    predict_raw = predict_fn

    def predict_fn(keep):  # noqa: F811 - timed wrapper
        t = time.perf_counter()
        p = predict_raw(keep)
        ms[tuple(keep)] = cpu_ms_fn(keep) if cpu_ms_fn else 1000 * (time.perf_counter() - t) / len(p)
        return p

    p12 = predict_fn(list(INDEPENDENT))

    def base(k, sel, keep, p):
        auc = macro_ci(y, p, patients, nb, seed)
        return {
            "cpu_ms_per_record": ms.get(tuple(keep)),
            "k": k,
            "selection": sel,
            "leads": ",".join(keep),
            "eval": "kar",
            "seeds": 1,
            "macro_auroc": auc[0],
            "ci_low": auc[1],
            "ci_high": auc[2],
            "macro_auprc": macro_auprc(y, p),
            "pct_of_12lead": 100 * auc[0] / macro_ci(y, p12, patients, 1, 0)[0],
        }

    rows = [base(12, "12-lead reference", list(INDEPENDENT), p12)]
    for k in c1["ks"]:
        xai, clin = ranking[:k], CLINICAL.get(k)
        rnd = {f"random_{j}": rand[f"rand_k{k}_{j}"] for j in range(1, c1["kar_random_per_k"] + 1)}
        ps = {
            "xai": predict_fn(xai),
            **({"clinical": predict_fn(clin)} if clin else {}),
            **{s: predict_fn(v) for s, v in rnd.items()},
        }
        same = clin is not None and set(xai) == set(clin)
        rp = [ps[s] for s in rnd]
        d = diff_vs_reference(y, ps["xai"], rp, patients, nb, seed)
        xrow = base(k, "xai = clinical (identical subset)" if same else "xai", xai, ps["xai"])
        xrow |= {
            "delta_vs_random": d["diff"],
            "delta_ci_low": d["ci_low"],
            "delta_ci_high": d["ci_high"],
            "p_value": d["p_value"],
            "P8.1_xai_beats_random": bool(d["ci_low"] > 0),
        }
        if clin is not None:
            if same:
                xrow["P8.1_xai_matches_clinical"] = "identical subset (by construction)"
            else:
                dc = diff_vs_reference(y, ps["xai"], [ps["clinical"]], patients, nb, seed)
                xrow |= {
                    "delta_vs_clinical": dc["diff"],
                    "P8.1_xai_matches_clinical": bool(
                        dc["ci_low"] <= 0 <= dc["ci_high"] or abs(dc["diff"]) < c1["match_abs_diff_below"]
                    ),
                }
        rows.append(xrow)
        if clin is not None and not same:
            rows.append(base(k, "clinical", clin, ps["clinical"]))
        rows += [base(k, s, rnd[s], ps[s]) for s in rnd]
    rows.append(
        base(8, "all independent: identical to 12-lead by construction (control, not evidence)", list(INDEPENDENT), p12)
    )
    return rows


def reliance_verdicts(m14_dir: Path, dev_dir: Path, sha: str, pr: dict, ci) -> dict:
    """P7 on the fold-10 probe set: per-sample CR and dlogit from the DGX tables, population CD AUROC change on val_a
    (the quantity SPEC §10 defines), verdicts per seed (p7_verdicts) and the D-036 conjunctive combination."""
    per_seed, verdicts = {}, {}
    for s in (0, 1):
        rho_sum = {}
        for r in RHOS:
            run = f"resnet1d_wang_superdiag_artifact_rho{r}_s{s}_{sha}"
            df = pd.read_parquet(m14_dir / run / "probe_test.parquet").assign(seed=s)
            pop = json.loads((dev_dir / run / "population.json").read_text())
            rho_sum[r] = summarize_rho(df, pop["cd_auroc_change"], ci)
        per_seed[s] = rho_sum
        verdicts[s] = p7_verdicts(rho_sum, pr)
    strip = {s: {r: {k: v for k, v in d.items() if k != "pairs"} for r, d in rs.items()} for s, rs in per_seed.items()}
    return {
        "per_seed_summary": strip,
        "P7_per_seed": verdicts,
        "P7": p7_pooled(verdicts),
        "population_term": "val_a (SPEC §10)",
    }


def reliance_table(rel: dict) -> pd.DataFrame:
    """SPEC §10 reliance_table columns, one row per seed x rho x method."""
    rows = []
    for s, rs in rel["per_seed_summary"].items():
        for r, d in rs.items():
            for m, (med, lo, hi) in d["cr"].items():
                v = rel["P7_per_seed"][s].get(m, {})
                rows.append(
                    {
                        "seed": s,
                        "rho": r,
                        "method": m,
                        "cr_median": med,
                        "cr_ci_low": lo,
                        "cr_ci_high": hi,
                        "abs_dlogit_median": d["abs_dlogit_median"],
                        "cd_auroc_change_val_a": d["cd_auroc_change"],
                        "spearman_cr_abs_dlogit": v.get("spearman_cr_abs_dlogit"),
                    }
                )
    return pd.DataFrame(rows)


def _complete_verdicts(f: Path) -> dict:
    if not f.is_file():
        raise SystemExit(f"{f} missing")
    info = json.loads(f.read_text())
    if info.get("partial"):
        raise SystemExit(f"{f} comes from a partial (--n) battery")
    return info


def scorecard_inputs(verdicts_file: Path, p7: dict, post_unlock_file: Path | None = None) -> dict:
    """Battery verdicts (must exist and be complete, D-039 adds P4.1 and the infill strategy) with the pooled P7.2 /
    P7.3 per method and P2.3 from the post-unlock random-logit run (D-038). A check without a verdict is marked
    "not evaluated", so T2 applies the D-021 cap."""
    info = _complete_verdicts(verdicts_file)
    post = _complete_verdicts(post_unlock_file)["verdicts"] if post_unlock_file is not None else {}
    out = {"runtime": info.get("runtime"), "P7.1_valid_pooled": p7["P7.1_valid"], "verdicts": {}}
    for m, v in info["verdicts"].items():
        if m.startswith("_"):
            continue
        out["verdicts"][m] = {
            **v,
            "P4.1": v.get("P4.1", "not evaluated"),
            "P2.3": post.get(m, {}).get("P2.3", v.get("P2.3", "not evaluated")),
            "P7.1_valid": p7["P7.1_valid"],  # read per method by the P9 rule (criteria.p9_label)
            "P7.2": p7.get(m, {}).get("P7.2", "not evaluated"),
            "P7.3": p7.get(m, {}).get("P7.3", "not evaluated"),
        }
    return out


# ---------------------------------------------------------------- sections (real data)
def predict_run(run: str, ids: np.ndarray, meta: pd.DataFrame, y_all_cache: dict, device: str = "cpu") -> dict:
    d = RES / "runs" / run
    cfg = load_config(d / "config.yaml")
    key = (cfg.task, cfg.data.min_likelihood)
    if key not in y_all_cache:
        y_all_cache[key] = targets(cfg, meta)
    y_all, classes = y_all_cache[key]
    split = make_splits(meta)
    seed = json.loads((d / "run.json").read_text()).get("seed", 0)
    tfs = _record_transforms(
        cfg, meta, {"train": split["train"], "eval": ids}, y_all, Normalizer.load(PROCESSED / "normalizer.json"), seed
    )
    model, _ = load_run(run)
    model = model.to(device)
    y = y_all[rows_of(meta, ids)]
    logits = predict(
        model, ECGDataset(ids, y.astype(np.float32), None, augment=None, record_transform=tfs["eval"]), device=device
    )
    r = json.loads((d / "run.json").read_text())
    return {
        "logits": logits,
        "y": y.astype(int),
        "classes": classes,
        "n_params": r.get("n_params"),
        "leads": r.get("leads", "all"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--device", default="cpu", choices=("cpu", "cuda"), help="forward passes only (D-043: DGX GPU allowed)"
    )
    a = ap.parse_args()
    runs = check_preconditions(FLAG, FROZEN, FROZEN_REF, FINAL, PARTIAL)
    dev = str(resolve_device(a.device))  # TF32 off and deterministic flags on CUDA (D-037)
    check_inputs(required_inputs(runs))  # every DGX output this run consumes exists, before anything is written
    t0 = time.strftime("%Y-%m-%dT%H:%M:%S")
    PARTIAL.mkdir(parents=True)
    (PARTIAL / "preds").mkdir()
    pr = load_prereg()
    nb, bseed = pr["P0"]["bootstrap_n"], pr["P0"]["bootstrap_seed"]
    meta = load_meta()
    split = make_splits(meta)
    ids = split[EVAL_SPLIT]
    patients = meta.loc[ids, "patient_id"].to_numpy()
    log = lambda m: print(f"[final] {m}", flush=True)  # noqa: E731

    # 1. predictions of every frozen run (forward only) + model metrics
    preds, cache, rows = {}, {}, []
    for run in runs:
        out = predict_run(run, ids, meta, cache, dev)
        preds[run] = out
        np.savez(PARTIAL / "preds" / f"{run}.npz", ids=ids, logits=out["logits"], y=out["y"], classes=out["classes"])
        rows.append(metrics_row(run, out["y"], sigmoid(out["logits"]), patients, out["classes"], nb, bseed))
        log(f"{run}: macro AUROC {rows[-1]['macro_auroc']:.4f}")
    rows += seed_summary_rows(rows, pr["criteria"]["P1.2"])
    import joblib

    from ecgxai.glassbox.features import load_features

    X = load_features(meta, ids)
    y_super = preds[MAIN]["y"]
    for name in GLASSBOX:
        f = RES / "glassbox" / "models" / f"{name}.joblib"
        if f.is_file():
            p = joblib.load(f).predict(X)
            np.savez(PARTIAL / "preds" / f"glassbox_{name}.npz", ids=ids, p=p)
            rows.append(metrics_row(name, y_super, p, patients, preds[MAIN]["classes"], nb, bseed))
    pd.DataFrame(rows).to_csv(PARTIAL / "model_metrics.csv", index=False)

    # 2. interventions (thresholds from the val_a predictions of each run)
    def load(run: str) -> dict:
        o = preds[run]
        return {
            "run": run,
            "ids": ids,
            "y": o["y"],
            "p": sigmoid(o["logits"]),
            "n_params": o["n_params"],
            "leads": o["leads"],
            "patients": patients,
            "classes": o["classes"],
        }

    def load_thr(run: str) -> dict:
        z = np.load(RES / "runs" / run / "preds_val_a.npz")
        return {"ids": z["ids"], "y": z["y"].astype(int), "p": sigmoid(z["logits"])}

    rid = lambda name, s: f"{name}_s{s}_{SHA}"  # noqa: E731
    ident = json.loads((REPO_ROOT / "configs/train/grid/queues/r5_xai_identical.json").read_text())
    xai = {}
    for k in pr["criteria"]["P8.1"]["ks"]:
        name = f"resnet1d_wang_superdiag_leads_xai_k{k}"
        xai[k] = (
            f"{ident[name]['equals']}_s0_{SHA}"
            if name in ident
            else next(r for r in runs if r.startswith(name + "_s0_"))
        )
    lead_reduction_roar(load, rid, MAIN, pr, xai, nb, bseed).to_csv(PARTIAL / "lead_reduction_roar.csv", index=False)
    fairness_reweight(load, load_thr, rid, meta, pr, nb, bseed).to_csv(PARTIAL / "fairness_reweight.csv", index=False)
    summ, long = fairness_postprocessing(load, load_thr, rid, meta, pr)  # ThresholdOptimizer fitted on val_a (D-041)
    summ.to_csv(PARTIAL / "fairness_threshold_optimizer.csv", index=False)
    long.to_csv(PARTIAL / "fairness_long.csv", index=False)
    for name, df in noise_tables(load, rid, meta, pr, nb, bseed).items():
        df.to_csv(PARTIAL / f"{name}.csv", index=False)
    log("ROAR, fairness, noise tables written")

    # 3. KAR on R1 s0: XAI-ranked (val_a lead ranking), clinical and 3 seeded random subsets per k
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from make_grid_configs import random_subsets  # deterministic, the same subsets as the R5 grid

    ranking = json.loads((RES / "global" / "lead_ranking.json").read_text())["ranking"]
    model_cpu, classes = load_run(MAIN)
    model = load_run(MAIN)[0].to(dev)
    x_cpu = torch.from_numpy(np.asarray(load_signals()[rows_of(meta, ids)], dtype=np.float32))
    x = x_cpu.to(dev)
    mu = model.mu[:, 0].detach()
    mu_cpu = model_cpu.mu[:, 0].detach()
    rand = random_subsets()

    def cpu_ms(keep, n=CPU_TIMING_RECORDS):  # D-040: CPU cost per record, whatever device runs the evaluation
        xs = x_cpu[:n]
        t = time.perf_counter()
        logits_of(model_cpu, kar_input(xs, keep, mu_cpu))
        return 1000 * (time.perf_counter() - t) / len(xs)

    pd.DataFrame(
        kar_rows(
            lambda keep: sigmoid(logits_of(model, kar_input(x, keep, mu))),
            ranking,
            rand,
            y_super,
            patients,
            pr["criteria"]["P8.1"],
            nb,
            bseed,
            cpu_ms_fn=cpu_ms,
        )
    ).to_csv(PARTIAL / "lead_reduction_kar.csv", index=False)
    log("KAR written")

    # 4. calibration and conformal (temperature on val_a, CRC on the conformal half of fold 9; evaluated here)
    target = pr["criteria"]["P8.5"]["recall_target"]
    _, _, res = conformal_run(RES / "runs" / MAIN, meta, target, logits_eval=preds[MAIN]["logits"], y_eval=y_super)
    row = summary_row(MAIN, res, meta.loc[ids, "sex_label"].to_numpy(), target, split_label="fold 10 (frozen)")
    row["P8.5_pass"] = bool(row["empirical_recall"] >= pr["criteria"]["P8.5"]["min_empirical_recall"])
    row["P8.6_pass"] = bool(row["classes_ece_improved"] >= pr["criteria"]["P8.6"]["min_classes_improved"])
    pd.DataFrame([row]).to_csv(PARTIAL / "conformal.csv", index=False)
    log("conformal written")

    # 5. grouped PFI and wave ablations of R1 s0 on fold 10 (SPEC §8.3 / §12)
    seg = torch.from_numpy(np.asarray(load_segments()["seg"][rows_of(meta, ids)])).to(dev)
    pd.concat(
        [
            grouped_pfi(model, x, y_super, u, classes, n_repeats=10, seed=0).assign(unit_type=u)
            for u in ("group", "lead")
        ]
    ).to_csv(PARTIAL / "pfi.csv", index=False)
    wave_ablation_importance(model, x, y_super, seg, classes, mu.cpu().numpy()).to_csv(
        PARTIAL / "wave_ablation.csv", index=False
    )
    group_wave_ablation(model, x, y_super, seg, classes, mu.cpu().numpy()).to_csv(
        PARTIAL / "group_wave_ablation.csv", index=False
    )
    log("PFI and ablations written")

    # 6. reliance (SPEC §10: per-sample terms on the fold-10 probe set from the DGX; the population term is the
    #    val_a quantity SPEC §10 defines) and P7 verdicts per seed + D-036 pooled
    ci = lambda v, p: median_ci(v, p, pr["P0"]["bootstrap_n"], pr["P0"]["bootstrap_seed"], pr["P0"]["ci_level"])  # noqa: E731
    rel = reliance_verdicts(RES / "reliance_m14", RES / "reliance", SHA, pr, ci)
    (PARTIAL / "reliance.json").write_text(json.dumps(rel, indent=1, default=_json) + "\n")
    reliance_table(rel).to_csv(PARTIAL / "reliance.csv", index=False)
    log(f"reliance written (P7.1 pooled: {rel['P7']['P7.1_valid']})")

    # 7. scorecard inputs: DGX battery verdicts on the fold-10 probe set + P7; checks this audit does not run are
    #    marked "not evaluated" so T2 applies the D-021 cap
    sc = scorecard_inputs(
        RES / "xai_eval_m14" / MAIN / "probe_test" / "verdicts.json",
        rel["P7"],
        RES / "xai_eval_m14_post" / MAIN / "probe_test" / "verdicts.json",
    )
    r4b = RES / "xai_eval_m14_r4b" / MAIN / "probe_test" / "verdicts.json"
    sc["_exploratory_R4b_label"] = json.loads(r4b.read_text()).get("verdicts") if r4b.is_file() else "not run"
    (PARTIAL / "scorecard_inputs.json").write_text(json.dumps(sc, indent=1, default=_json) + "\n")

    write_manifest(
        PARTIAL,
        runs,
        {
            "started": t0,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "frozen_models_sha256": sha256(FROZEN),
            "runtime": runtime_info(dev.split(":")[0]),
            "n_records": int(len(ids)),
            "n_patients": int(len(set(patients))),
            "sections": sorted(p.name for p in PARTIAL.iterdir()),
        },
    )
    publish(PARTIAL, FINAL)
    log(f"done -> {FINAL}")


if __name__ == "__main__":
    main()
