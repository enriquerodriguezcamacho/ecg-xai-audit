"""Global explanations and the independent-lead ranking (SPEC §7 regions, §8.3, §11.1; M8). Development data only.

uv run python scripts/run_global.py --runs <R1 s0>,<R1 s1>,<R1 s2> --ig-baseline <zero|lowpass|normbeat> \
    [--methods course] [--only profiles,pfi,ablation,sensitivity,ranking,glassbox] [--n <records>]

- profiles: cohort profiles (N, 7, 6) of every cached probe_val map, restricted to correctly predicted positives
  (target-class probability >= the run's F1-optimal val_a threshold), with patient-bootstrap CIs of the mean per cell.
- pfi / ablation: grouped PFI (group and independent lead, 10 repeats), wave ablation (interp, mean) and the 42-cell
  ablation (interp), on rank_val, for the first run (R1 s0).
- sensitivity: sensitivity profiles on the correctly predicted probe_val positives (first run).
- ranking: results/global/lead_ranking.json from independent-space IG with ``--ig-baseline`` on rank_val (first run);
  the baseline is a human choice recorded in docs/decisions.md (SPEC §11.1), so there is no default.
- glassbox: (7, 6) region importance of the LR / EBM glass-box per class vs the CNN profile; needs results/glassbox.
Every id set is checked to be val_a (``check_val_a``); fold-10 versions run only in the frozen final evaluation.
"""

import argparse
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import torch

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta, load_segments, load_signals, rows_of
from ecgxai.data.labels import SUPERCLASSES
from ecgxai.data.segments import WAVES
from ecgxai.eval.metrics import check_val_a, choose_thresholds
from ecgxai.glassbox.regions import feature_region_map, region_importance
from ecgxai.leads import GROUPS, INDEPENDENT
from ecgxai.models.io import load_run
from ecgxai.utils import resolve_device, runtime_info
from ecgxai.xai.context import build_context, train_stats
from ecgxai.xai.global_ import (
    cohort_profile,
    glassbox_agreement,
    group_wave_ablation,
    grouped_pfi,
    lead_scores,
    rank_leads,
    wave_ablation_importance,
)
from ecgxai.xai.ig_baselines import BASELINES
from ecgxai.xai.registry import resolve_methods
from ecgxai.xai.sensitivity import sensitivity_profile
from ecgxai.xai.store import AttributionStore
from ecgxai.xai_eval.criteria import load_prereg
from ecgxai.xai_eval.stats import _boot

RES = REPO_ROOT / "results"
OUT = RES / "global"
CHECKS = ("profiles", "pfi", "ablation", "sensitivity", "ranking", "glassbox")


def correct_positives(run: str, ids: np.ndarray, targets: np.ndarray, classes: list[str]) -> np.ndarray:
    """(P,) bool: the target class is a true label and its val_a-calibrated prediction is positive."""
    z = np.load(RES / "runs" / run / "preds_val_a.npz")
    p = 1 / (1 + np.exp(-z["logits"]))
    thr = choose_thresholds(z["y"], p, ids=z["ids"])
    pos = {int(i): k for k, i in enumerate(z["ids"])}
    rows = np.array([pos[int(i)] for i in ids])
    return (z["y"][rows, targets] == 1) & (p[rows, targets] >= thr[targets])


def mean_ci(profiles: np.ndarray, patients: np.ndarray, n: int, seed: int, level: float) -> tuple[np.ndarray, ...]:
    """Cell-wise mean of (N, 7, 6) profiles with patient-bootstrap percentile CIs (NaN cells ignored)."""
    point = np.nanmean(profiles, axis=0)
    b = np.stack(list(_boot(lambda i: np.nanmean(profiles[i], axis=0), len(profiles), patients, n, seed)))
    a = (1 - level) / 2
    return point, np.nanquantile(b, a, axis=0), np.nanquantile(b, 1 - a, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, type=lambda s: [x for x in s.split(",") if x])
    ap.add_argument("--ig-baseline", required=True, choices=sorted(BASELINES))
    ap.add_argument("--methods", default="course")
    ap.add_argument("--only", default=",".join(CHECKS))
    ap.add_argument("--n", type=int, default=None, help="first n records of each set (smoke runs; marked partial)")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"), help="cpu (default) or cuda (DGX)")
    args = ap.parse_args()
    only = set(args.only.split(","))
    if only - set(CHECKS):
        raise SystemExit(f"unknown parts {sorted(only - set(CHECKS))}")
    p0 = load_prereg()["P0"]
    bs = (p0["bootstrap_n"], p0["bootstrap_seed"], p0["ci_level"])
    meta, sig, segs = load_meta(), load_signals(), load_segments()
    probes = json.loads((RES / "probe_ids.json").read_text())
    rank_val = np.array(probes["rank_val"][: args.n])
    check_val_a(rank_val)
    first, n_tag = args.runs[0], (f"_n{args.n}" if args.n else "")
    device = resolve_device(args.device)
    model, classes = load_run(first)
    model = model.to(device)
    mu = model.mu[:, 0].detach().cpu().numpy()
    store = AttributionStore()
    status = {"runs": args.runs, "partial": args.n is not None, "not_run": {}, "runtime": runtime_info(args.device)}

    def records(ids):
        rows = rows_of(meta, ids)
        return (
            torch.from_numpy(np.asarray(sig[rows], dtype=np.float32)).to(device),
            torch.from_numpy(np.asarray(segs["seg"][rows])),
            rows,
        )

    if "profiles" in only or "sensitivity" in only:
        for run in args.runs:
            out = OUT / run
            out.mkdir(parents=True, exist_ok=True)
            m_run, cls_run = load_run(run)
            m_run = m_run.to(device)
            saved = {}
            for method in resolve_methods(args.methods):
                if not store.path(run, method, "probe_val").is_file():
                    status["not_run"][f"profiles:{run}:{method}"] = "no cached probe_val attributions"
                    continue
                z = store.get(run, method, "probe_val")
                ids, t = z["ids"][: args.n], z["targets"][: args.n]
                check_val_a(ids)
                ok = correct_positives(run, ids, t, cls_run)
                x, seg, _ = records(ids[ok])
                prof = cohort_profile(torch.from_numpy(z["group_time"][: args.n][ok]), seg)
                pts = meta.loc[ids[ok], "patient_id"].to_numpy()
                for k, c in enumerate(cls_run):
                    sel = t[ok] == k
                    if sel.sum() >= 2:
                        mean, lo, hi = mean_ci(prof[sel], pts[sel], *bs)
                        saved |= {
                            f"{method}|{c}|mean": mean,
                            f"{method}|{c}|lo": lo,
                            f"{method}|{c}|hi": hi,
                            f"{method}|{c}|n": np.array(int(sel.sum())),
                        }
                if "sensitivity" in only and run == first and method == "saliency":
                    sensitivity_profile(m_run, x, torch.from_numpy(t[ok]), seg, cls_run).to_csv(
                        out / f"sensitivity_profile{n_tag}.csv", index=False
                    )
            if saved:
                np.savez(out / f"cohort_profile{n_tag}.npz", groups=np.array(GROUPS), waves=np.array(WAVES), **saved)
    x_r, seg_r, rows_r = records(rank_val)
    y_r = meta.loc[rank_val, [f"y_{c}" for c in SUPERCLASSES]].to_numpy(int)
    out = OUT / first
    out.mkdir(parents=True, exist_ok=True)
    if "pfi" in only:
        pd.concat(
            [
                grouped_pfi(model, x_r, y_r, unit, classes, n_repeats=10, seed=0).assign(unit_type=unit)
                for unit in ("group", "lead")
            ]
        ).to_csv(out / f"pfi{n_tag}.csv", index=False)
    if "ablation" in only:
        wave_ablation_importance(model, x_r, y_r, seg_r, classes, mu).to_csv(
            out / f"wave_ablation{n_tag}.csv", index=False
        )
        group_wave_ablation(model, x_r, y_r, seg_r, classes, mu).to_csv(
            out / f"group_wave_ablation{n_tag}.csv", index=False
        )
    if "ranking" in only:
        ctx = build_context(rank_val, rows_r, model, train_stats(), segs["rpeaks"], 0)
        b = BASELINES[args.ig_baseline](x_r, ctx)
        scores = lead_scores(model, x_r, len(classes), b)
        ranking = rank_leads(scores)
        res = {
            "run_id": first,
            "ig_baseline": args.ig_baseline,
            "split": "rank_val",
            "n": int(len(rank_val)),
            "rank_val_sha256": hashlib.sha256(json.dumps(rank_val.tolist()).encode()).hexdigest(),
            "ranking": ranking,
            "mean_abs_contribution": dict(
                zip(
                    INDEPENDENT,
                    np.nanmean(scores, axis=(0, 1)).tolist(),
                    strict=True,
                )
            ),
            "partial": args.n is not None,
        }
        path = OUT / f"lead_ranking{n_tag}.json"
        if path.exists():
            raise SystemExit(f"{path} exists; the ranking is written once (delete only with a decisions.md entry)")
        path.write_text(json.dumps(res, indent=1) + "\n")
        print(f"[global] lead ranking ({args.ig_baseline}): {ranking}")
    if "glassbox" in only:
        gb_dir, prof_file = RES / "glassbox" / "models", OUT / first / f"cohort_profile{n_tag}.npz"
        if not gb_dir.is_dir() or not prof_file.is_file():
            status["not_run"]["glassbox"] = "results/glassbox models or the CNN cohort profile missing"
        else:
            prof, rows = np.load(prof_file), []
            for name in ("lr_features", "ebm_features"):
                f = gb_dir / f"{name}.joblib"
                if not f.is_file():
                    status["not_run"][f"glassbox:{name}"] = "model missing"
                    continue
                gb = joblib.load(f)
                rmap = feature_region_map(gb.columns)
                for k, c in enumerate(SUPERCLASSES):
                    cells, unmapped = region_importance(gb, k, rmap)
                    for method in resolve_methods(args.methods):
                        key = f"{method}|{c}|mean"
                        if key in prof.files:
                            rows.append(
                                {
                                    "glassbox": name,
                                    "class": c,
                                    "method": method,
                                    "unmapped_share": unmapped,
                                    **glassbox_agreement(prof[key], cells),
                                }
                            )
                    np.save(RES / "glassbox" / f"region_importance_{name}_{c}{n_tag}.npy", cells)
            pd.DataFrame(rows).to_csv(RES / "glassbox" / f"region_agreement{n_tag}.csv", index=False)
    (OUT / f"status{n_tag}.json").write_text(json.dumps(status, indent=1) + "\n")
    print(f"[global] done; not run: {status['not_run']}")


if __name__ == "__main__":
    main()
