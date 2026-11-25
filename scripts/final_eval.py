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
- model_metrics.csv        T1: macro AUROC (patient-bootstrap CI), AUPRC, Fmax, per-class AUROC
- lead_reduction_roar.csv  P8.1 (ROAR: XAI-ranked vs random, vs clinical) and P8.2 (k = 8 vs 12)
- lead_reduction_kar.csv   P8.1 (KAR: removed independent leads replaced by the train mean on R1 s0)
- fairness_reweight.csv    P8.3 per seed + D-033 pooled; noise_aug.csv / bandpass.csv: P8.4 per seed + pooled
- conformal.csv            P8.5 / P8.6 (R1 s0)
- pfi.csv, wave_ablation.csv   grouped PFI and wave ablation of R1 s0 on fold 10
- reliance_per_sample.json P7 per-sample summaries from the DGX tables on the fold-10 probe set (population change
                           and pooled verdict: see the note inside, D-036)
- scorecard_inputs.json    verdicts of the DGX battery on the fold-10 probe set (T2 input)
- MANIFEST.json            git sha, run_ids, sha256 of every output, timestamps, runtime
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
from ecgxai.interventions.calibration_conformal import calibrate_and_control, summary_row
from ecgxai.interventions.dev_tables import diff_vs_reference, macro_ci
from ecgxai.interventions.tables import fairness_reweight, lead_reduction_roar, noise_tables
from ecgxai.leads import INDEPENDENT
from ecgxai.models.io import load_run
from ecgxai.perturb import replace_u
from ecgxai.train.loop import _record_transforms, predict, targets
from ecgxai.utils import runtime_info
from ecgxai.xai.global_ import grouped_pfi, wave_ablation_importance
from ecgxai.xai_eval.criteria import load_prereg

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


# ---------------------------------------------------------------- sections (real data)
def predict_run(run: str, ids: np.ndarray, meta: pd.DataFrame, y_all_cache: dict) -> dict:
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
    y = y_all[rows_of(meta, ids)]
    logits = predict(model, ECGDataset(ids, y.astype(np.float32), None, augment=None, record_transform=tfs["eval"]))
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
    ap.add_argument("--skip-pfi", action="store_true", help="skip grouped PFI / wave ablation (slow on CPU)")
    a = ap.parse_args()
    runs = check_preconditions(FLAG, FROZEN, FROZEN_REF, FINAL, PARTIAL)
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
        out = predict_run(run, ids, meta, cache)
        preds[run] = out
        np.savez(PARTIAL / "preds" / f"{run}.npz", ids=ids, logits=out["logits"], y=out["y"], classes=out["classes"])
        rows.append(metrics_row(run, out["y"], sigmoid(out["logits"]), patients, out["classes"], nb, bseed))
        log(f"{run}: macro AUROC {rows[-1]['macro_auroc']:.4f}")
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
    for name, df in noise_tables(load, rid, meta, pr, nb, bseed).items():
        df.to_csv(PARTIAL / f"{name}.csv", index=False)
    log("ROAR, fairness, noise tables written")

    # 3. KAR on R1 s0: XAI-ranked (val_a lead ranking), clinical and 3 seeded random subsets per k
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from make_grid_configs import random_subsets  # deterministic, the same subsets as the R5 grid

    ranking = json.loads((RES / "global" / "lead_ranking.json").read_text())["ranking"]
    model, classes = load_run(MAIN)
    x = torch.from_numpy(np.asarray(load_signals()[rows_of(meta, ids)], dtype=np.float32))
    mu = (
        model.mu[:, 0].detach()
        if hasattr(model, "mu")
        else torch.as_tensor(Normalizer.load(PROCESSED / "normalizer.json").mu, dtype=torch.float32)
    )
    rand = random_subsets()
    p12 = sigmoid(logits_of(model, x))
    rows = []
    for k in pr["criteria"]["P8.1"]["ks"]:
        sets = {"xai": ranking[:k], **({"clinical": CLINICAL[k]} if k in CLINICAL else {})}
        sets |= {
            f"random_{j}": rand[f"rand_k{k}_{j}"] for j in range(1, pr["criteria"]["P8.1"]["kar_random_per_k"] + 1)
        }
        ps = {sel: sigmoid(logits_of(model, kar_input(x, keep, mu))) for sel, keep in sets.items()}
        rp = [ps[s] for s in ps if s.startswith("random_")]
        for sel, keep in sets.items():
            auc = macro_ci(y_super, ps[sel], patients, nb, bseed)
            row = {
                "k": k,
                "selection": sel,
                "leads": ",".join(keep),
                "eval": "kar",
                "macro_auroc": auc[0],
                "ci_low": auc[1],
                "ci_high": auc[2],
                "pct_of_12lead": 100 * auc[0] / macro_ci(y_super, p12, patients, 1, 0)[0],
            }
            if sel == "xai":
                d = diff_vs_reference(y_super, ps[sel], rp, patients, nb, bseed)
                row |= {
                    "delta_vs_random": d["diff"],
                    "delta_ci_low": d["ci_low"],
                    "delta_ci_high": d["ci_high"],
                    "P8.1_xai_beats_random": bool(d["ci_low"] > 0),
                }
                if "clinical" in ps:
                    dc = diff_vs_reference(y_super, ps[sel], [ps["clinical"]], patients, nb, bseed)
                    row |= {
                        "delta_vs_clinical": dc["diff"],
                        "P8.1_xai_matches_clinical": bool(
                            dc["ci_low"] <= 0 <= dc["ci_high"]
                            or abs(dc["diff"]) < pr["criteria"]["P8.1"]["match_abs_diff_below"]
                        ),
                    }
            rows.append(row)
    pd.DataFrame(rows).to_csv(PARTIAL / "lead_reduction_kar.csv", index=False)
    log("KAR written")

    # 4. calibration and conformal (temperature on val_a, CRC on the conformal half of fold 9; evaluated here)
    za, zb = (np.load(RES / "runs" / MAIN / f"preds_val_{h}.npz") for h in ("a", "b"))
    target = pr["criteria"]["P8.5"]["recall_target"]
    res = calibrate_and_control(
        za["logits"],
        za["y"].astype(int),
        za["ids"],
        zb["logits"],
        zb["y"].astype(int),
        target,
        logits_eval=preds[MAIN]["logits"],
        y_eval=y_super,
    )
    row = summary_row(MAIN, res, meta.loc[ids, "sex_label"].to_numpy(), target, split_label="fold 10 (frozen)")
    row["P8.5_pass"] = bool(row["empirical_recall"] >= pr["criteria"]["P8.5"]["min_empirical_recall"])
    row["P8.6_pass"] = bool(row["classes_ece_improved"] >= pr["criteria"]["P8.6"]["min_classes_improved"])
    pd.DataFrame([row]).to_csv(PARTIAL / "conformal.csv", index=False)
    log("conformal written")

    # 5. grouped PFI and wave ablation of R1 s0 on fold 10
    if not a.skip_pfi:
        seg = torch.from_numpy(np.asarray(load_segments()["seg"][rows_of(meta, ids)]))
        pd.concat(
            [
                grouped_pfi(model, x, y_super, u, classes, n_repeats=10, seed=0).assign(unit_type=u)
                for u in ("group", "lead")
            ]
        ).to_csv(PARTIAL / "pfi.csv", index=False)
        wave_ablation_importance(model, x, y_super, seg, classes, mu.numpy()).to_csv(
            PARTIAL / "wave_ablation.csv", index=False
        )
        log("PFI and wave ablation written")

    # 6. reliance and scorecard inputs from the DGX outputs on the fold-10 probe set
    rel = RES / "reliance_m14" / "summary_probe_test.json"
    rel_out = json.loads(rel.read_text()) if rel.is_file() else {"missing": str(rel)}
    rel_out["note"] = (
        "P7.1 needs a population CD AUROC change; on fold 10 the training artefact assignment does not "
        "exist (assign_artifact refuses fold 10), so the pooled P7 verdict is left to a human decision"
    )
    (PARTIAL / "reliance_per_sample.json").write_text(json.dumps(rel_out, indent=1, default=str) + "\n")
    vf = RES / "xai_eval_m14" / MAIN / "probe_test" / "verdicts.json"
    (PARTIAL / "scorecard_inputs.json").write_text(vf.read_text() if vf.is_file() else json.dumps({"missing": str(vf)}))

    write_manifest(
        PARTIAL,
        runs,
        {
            "started": t0,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "frozen_models_sha256": sha256(FROZEN),
            "runtime": runtime_info("cpu"),
            "n_records": int(len(ids)),
            "n_patients": int(len(set(patients))),
        },
    )
    publish(PARTIAL, FINAL)
    log(f"done -> {FINAL}")


if __name__ == "__main__":
    main()
