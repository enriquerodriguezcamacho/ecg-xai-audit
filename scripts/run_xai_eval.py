"""Core XAI evaluation battery (SPEC §9, M9) on cached attributions; per-sample tables, aggregates and verdicts.

uv run python scripts/run_xai_eval.py --run <R1 s0 run_id> --split probe_val --suite core \
    [--methods course,controls] [--only mprt,deletion,...] [--n 10] \
    [--shuffled-run <R4>] [--seed-runs <R1 s1>,<R1 s2>] [--arch-run <R3 s0>] [--sub-run <R2 s0>]

Reads the AttributionStore (results/xai/<run>/<method>/<split>.npz); randomisation checks and faithfulness recompute
by design. Writes results/xai_eval/<run>/<split>/: <check>.parquet (one row per sample and method; metric modules
return per-sample arrays), summary.csv (median, IQR, skewness, kurtosis, n, worst class, patient-bootstrap CI of the
median) and verdicts.json (P2, P3.1-P3.3, P3.6, P5, P6; thresholds from configs/prereg.yaml). A check whose inputs
are missing (e.g. no --shuffled-run) is recorded as "not run" with the reason, never silently skipped.
Fold-10 probe sets are refused unless the run is frozen (check_split_allowed, M14).
"""

import argparse
import hashlib
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta, load_segments, load_signals, rows_of
from ecgxai.data.labels import SUPERCLASSES
from ecgxai.data.splits import make_splits
from ecgxai.eval.metrics import choose_thresholds
from ecgxai.models.io import load_run
from ecgxai.perturb import donor_bank, rr_features
from ecgxai.utils import resolve_device, runtime_info
from ecgxai.xai.context import build_context, train_stats
from ecgxai.xai.registry import (
    EXPLAINERS,
    METHOD_SETS,
    check_label_checks_allowed,
    check_split_allowed,
    resolve_methods,
)
from ecgxai.xai.store import AttributionStore
from ecgxai.xai_eval import criteria as C
from ecgxai.xai_eval.agreement import rank_agreement
from ecgxai.xai_eval.amplitude import amplitude_tracking
from ecgxai.xai_eval.complexity import entropy, gini
from ecgxai.xai_eval.criteria import load_prereg
from ecgxai.xai_eval.faithfulness import curve_auc, deletion_curve, random_floor
from ecgxai.xai_eval.levels import LEVELS
from ecgxai.xai_eval.localization import clinical_mask, coverage_ratio, load_mask_config, relevance_mass, relevance_rank
from ecgxai.xai_eval.randomization import cascading_mprt, label_randomization, random_logit
from ecgxai.xai_eval.robustness import p41_verdict, robustness
from ecgxai.xai_eval.stats import median_ci, paired_diff_ci, summarize, worst_class

OUT = REPO_ROOT / "results" / "xai_eval"
CORE_CHECKS = (
    "completeness",
    "mprt",
    "label",
    "random_logit",
    "deletion",
    "insertion",
    "agreement",
    "seed",
    "arch",
    "localization",
    "complexity",
    "amplitude",
    "robustness",
)
CORE_STRATEGIES = ("zero", "mean", "interp", "infill")  # PREREGISTRATION P3.1; infill added by D-039
CONTROLS = set(METHOD_SETS["controls"])
SEED = 0


def nanmean_quiet(a: np.ndarray) -> np.ndarray:
    """Mean over axis 0 ignoring NaN; a column that is all NaN (a sample whose random-floor curves are all undefined)
    gives NaN without numpy's "Mean of empty slice" RuntimeWarning. Same values as ``np.nanmean(a, axis=0)``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=0)


class Battery:
    """Shared state of one evaluation: model, records, stored maps, context builder."""

    def __init__(
        self, run: str, split: str, methods: list[str], n: int | None, store_root=None, device: str = "cpu"
    ) -> None:
        check_split_allowed(run, split)
        self.run, self.split = run, split
        self.store = AttributionStore(store_root) if store_root else AttributionStore()
        self.device = resolve_device(device)
        self.model, self.classes = load_run(run)
        self.model = self.model.to(self.device)
        avail = [m for m in methods if self.store.path(run, m, split).is_file()]
        self.missing_methods = sorted(set(methods) - set(avail))
        if not avail:
            raise SystemExit(f"no cached attributions for {run} {split} ({methods}); run make xai first")
        self.methods = avail
        first = self.store.get(run, avail[0], split)
        sl = slice(None, n)
        self.ids, self.targets = first["ids"][sl], first["targets"][sl]
        for m in avail[1:]:
            z = self.store.get(run, m, split)
            if not (np.array_equal(z["ids"][sl], self.ids) and np.array_equal(z["targets"][sl], self.targets)):
                raise RuntimeError(f"{m}: stored ids/targets differ from {avail[0]}")
        self.meta, sig, self.segs = load_meta(), load_signals(), load_segments()
        self.rows = rows_of(self.meta, self.ids)
        self.x = torch.from_numpy(np.asarray(sig[self.rows], dtype=np.float32)).to(self.device)
        self.seg = torch.from_numpy(np.asarray(self.segs["seg"][self.rows]))
        self.sub = torch.from_numpy(np.asarray(self.segs["sub"][self.rows]))
        self.patients = self.meta.loc[self.ids, "patient_id"].to_numpy()
        self.cls_names = np.array([self.classes[t] for t in self.targets])
        self.stats = train_stats()
        self.maps = {m: torch.from_numpy(self.store.get(run, m, split)["group_time"][sl]) for m in avail}
        self.kind = {m: self.store.get(run, m, split)["meta"]["kind"] for m in avail}
        self.extra = {
            m: {k[6:]: v[sl] for k, v in self.store.get(run, m, split).items() if k.startswith("extra_")} for m in avail
        }

    def ctx(self):
        return build_context(self.ids, self.rows, self.model, self.stats, self.segs["rpeaks"], SEED)

    def temporal(self, m: str) -> bool:
        return self.kind[m] == "temporal"

    def part(self, idx: np.ndarray):
        """(x, targets, ctx) of the samples ``idx`` (a block); the context follows the same records."""
        mask = np.zeros(len(self.ids), bool)
        mask[idx] = True
        return self.x[idx], torch.from_numpy(self.targets[idx]).to(self.x.device), self.ctx().subset(mask)

    def frame_idx(self, check: str, method: str, idx: np.ndarray, **cols) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "check": check,
                "method": method,
                "ecg_id": self.ids[idx],
                "patient_id": self.patients[idx],
                "class": self.cls_names[idx],
                **cols,
            }
        )

    def frame(self, check: str, method: str, **cols) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "check": check,
                "method": method,
                "ecg_id": self.ids,
                "patient_id": self.patients,
                "class": self.cls_names,
                **cols,
            }
        )


def _blocks(n: int, size: int) -> list[np.ndarray]:
    return [np.arange(i, min(i + size, n)) for i in range(0, n, size)]


def _bkey(idx: np.ndarray) -> str:
    return f"b{int(idx[0]):04d}-{int(idx[-1]):04d}"


class Checkpoint:
    """Per-block results under ``root`` (<check>/<method>[/<strategy>]/<block>.parquet), written atomically; a block
    that exists is loaded instead of recomputed. ``root`` None disables checkpointing. ECGXAI_EVAL_STOP_AFTER=k stops
    the run after k newly computed blocks (to test interruption and resume)."""

    def __init__(self, root: Path | None) -> None:
        self.root, self.computed = root, 0
        self.stop_after = int(os.environ.get("ECGXAI_EVAL_STOP_AFTER", "0")) or None

    def get(self, key: str, fn) -> pd.DataFrame:
        if self.root is None:
            return fn()
        path = self.root / f"{key}.parquet"
        if path.is_file():
            return pd.read_parquet(path)
        t0 = time.perf_counter()
        df = fn()
        with open(self.root / "timings.jsonl", "a") as f:  # wall time per computed block (D-039 infill rule, M14)
            f.write(json.dumps({"key": key, "seconds": round(time.perf_counter() - t0, 3)}) + "\n")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
        self.computed += 1
        if self.stop_after and self.computed >= self.stop_after:
            raise SystemExit(f"[xai_eval] stopped after {self.computed} new blocks (ECGXAI_EVAL_STOP_AFTER)")
        return df


def run_checks(b: Battery, only: set[str], args) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Per-sample tables per check, and the reason for every check that could not run."""
    tables, not_run = {}, {}
    if "completeness" in only:
        ig = [m for m in b.methods if m.startswith("ig_")]
        rows = [
            b.frame(
                "completeness",
                m,
                rel_delta=C.ig_rel_delta(b.extra[m]["convergence_delta"], b.extra[m]["abs_gap"]),
                n_steps=b.extra[m]["n_steps"],
            )
            for m in ig
        ]
        tables["completeness"] = pd.concat(rows) if rows else pd.DataFrame()
    ck = Checkpoint(args.ckpt_dir) if args.ckpt_dir else Checkpoint(None)
    blocks = _blocks(len(b.ids), args.block)
    if "mprt" in only:
        dfs = []
        for m in b.methods:
            for idx in blocks:

                def mprt_block(m=m, idx=idx):
                    x, tt, ctx = b.part(idx)
                    df = cascading_mprt(b.model, EXPLAINERS[m], x, tt, ctx, seed=SEED, temporal=b.temporal(m))
                    df["method"], df["ecg_id"] = m, b.ids[idx][df["sample"].to_numpy()]
                    df["patient_id"], df["class"] = b.patients[idx][df["sample"]], b.cls_names[idx][df["sample"]]
                    df["sample"] = idx[df["sample"].to_numpy()]
                    return df

                dfs.append(ck.get(f"mprt/{m}/{_bkey(idx)}", mprt_block))
        tables["mprt"] = pd.concat(dfs, ignore_index=True)
    if "label" in only:
        if args.shuffled_run:
            shuf, _ = load_run(args.shuffled_run)
            shuf = shuf.to(b.x.device)
            dfs = []
            for m in b.methods:
                for idx in blocks:

                    def label_block(m=m, idx=idx):
                        x, tt, ctx = b.part(idx)
                        r = label_randomization(EXPLAINERS[m], b.model, shuf, x, tt, ctx, temporal=b.temporal(m))
                        return b.frame_idx("label", m, idx, **{k: v for k, v in r.items() if k != "sample"})

                    dfs.append(ck.get(f"label/{m}/{_bkey(idx)}", label_block))
            tables["label"] = pd.concat(dfs, ignore_index=True)
        else:
            not_run["label"] = "no --shuffled-run (R4)"
    if "random_logit" in only:
        cols = [f"y_{c}" for c in b.classes] if all(c in SUPERCLASSES for c in b.classes) else None
        if cols is None:
            not_run["random_logit"] = "model classes are not superclasses (run on the superclass model)"
        else:
            y = b.meta.loc[b.ids, cols].to_numpy(int)
            dfs = []
            for m in b.methods:
                for idx in blocks:

                    def rl_block(m=m, idx=idx):
                        x, tt, ctx = b.part(idx)
                        v = random_logit(
                            b.model, EXPLAINERS[m], x, tt, y[idx], ctx=ctx, seed=SEED, temporal=b.temporal(m)
                        )
                        return b.frame_idx("random_logit", m, idx, spearman_abs=v)

                    dfs.append(ck.get(f"random_logit/{m}/{_bkey(idx)}", rl_block))
            tables["random_logit"] = pd.concat(dfs, ignore_index=True)
    mu = b.model.mu[:, 0].detach().cpu().numpy()
    donors = None
    strategies = tuple(args.strategies.split(","))
    if {"deletion", "insertion"} & only and "infill" in strategies:
        donors = infill_donors(b)  # (N, 12, T): NORM-only train donors, closest median RR, R peaks aligned
    for mode in ("deletion", "insertion"):
        if mode not in only:
            continue
        dfs = []
        for s in strategies:
            for idx in blocks:

                def floor_block(s=s, idx=idx, mode=mode):
                    x, tt, _ = b.part(idx)
                    fl = random_floor(
                        b.model,
                        x,
                        tt,
                        s,
                        train_mean_mv=mu,
                        n_rankings=10,
                        seed=SEED,
                        mode=mode,
                        ids=b.ids[idx],
                        donors=_donors(donors, idx, s, x),
                    )
                    return pd.DataFrame(
                        {"sample": idx, "auc_rand": nanmean_quiet(np.stack([curve_auc(c) for c in fl]))}
                    )

                floor = ck.get(f"{mode}/_floor/{s}/{_bkey(idx)}", floor_block)
                for m in b.methods:

                    def curve_block(s=s, idx=idx, m=m, mode=mode, floor=floor):
                        x, tt, _ = b.part(idx)
                        curves, valid = deletion_curve(
                            b.model,
                            x,
                            b.maps[m][idx],
                            tt,
                            s,
                            train_mean_mv=mu,
                            mode=mode,
                            donors=_donors(donors, idx, s, x),
                        )
                        return b.frame_idx(
                            mode,
                            m,
                            idx,
                            strategy=s,
                            auc=curve_auc(curves),
                            auc_rand=floor["auc_rand"].to_numpy(),
                            valid=valid,
                        )

                    dfs.append(ck.get(f"{mode}/{m}/{s}/{_bkey(idx)}", curve_block))
        tables[mode] = pd.concat(dfs, ignore_index=True)
    if "agreement" in only:
        dfs = []
        non_ctrl = [m for m in b.methods if m not in CONTROLS]
        for i, m1 in enumerate(b.methods):
            for m2 in b.methods[i + 1 :]:
                tmp = b.temporal(m1) or b.temporal(m2)
                for level in LEVELS if not tmp else ("time",):
                    r = rank_agreement(b.maps[m1], b.maps[m2], level, b.seg, temporal=tmp)
                    dfs.append(
                        b.frame(
                            "agreement",
                            f"{m1}|{m2}",
                            level=level,
                            both_non_control=m1 in non_ctrl and m2 in non_ctrl,
                            temporal=tmp,
                            **r,
                        )
                    )
        tables["agreement"] = pd.concat(dfs) if dfs else pd.DataFrame()
    for check, runs in (("seed", args.seed_runs), ("arch", [args.arch_run] if args.arch_run else None)):
        if check not in only:
            continue
        if not runs:
            not_run[check] = f"no --{'seed-runs' if check == 'seed' else 'arch-run'}"
            continue
        dfs = []
        for other in runs:
            for m in b.methods:
                p = b.store.path(other, m, b.split)
                if not p.is_file():
                    not_run[f"{check}:{other}:{m}"] = "no cached attributions"
                    continue
                z = b.store.get(other, m, b.split)
                if not np.array_equal(z["ids"][: len(b.ids)], b.ids):
                    raise RuntimeError(f"{other} {m}: ids differ from {b.run}")
                level = "time" if b.temporal(m) else "group_segment"
                r = rank_agreement(
                    b.maps[m], torch.from_numpy(z["group_time"][: len(b.ids)]), level, b.seg, temporal=b.temporal(m)
                )
                dfs.append(b.frame(check, m, other_run=other, level=level, **r))
        tables[check] = pd.concat(dfs) if dfs else pd.DataFrame()
    if "localization" in only:
        tables_loc, reason = localization(b, args)
        if reason:
            not_run["localization"] = reason
        else:
            tables["localization"] = tables_loc
    if "complexity" in only:
        tables["complexity"] = pd.concat(
            b.frame(
                "complexity",
                m,
                gini=gini(b.maps[m], temporal=b.temporal(m)),
                entropy=entropy(b.maps[m], temporal=b.temporal(m)),
            )
            for m in b.methods
        )
    if "amplitude" in only:
        tables["amplitude"] = pd.concat(
            b.frame("amplitude", m, spearman=amplitude_tracking(b.maps[m], b.x, temporal=b.temporal(m)))
            for m in b.methods
        )
    if "robustness" in only:  # P4.1: recomputes maps on noisy copies (SPEC §9), so it is checkpointed per block
        thr = run_thresholds(b.run)
        sigma = load_prereg()["criteria"]["P4.1"]["noise_frac"] * b.stats["median_lead1_std_mv"]
        dfs = []
        for m in b.methods:
            for idx in blocks:

                def rob_block(m=m, idx=idx):
                    x, tt, ctx = b.part(idx)
                    r = robustness(b.model, EXPLAINERS[m], x, tt, ctx, thr, sigma, seed=SEED, temporal=b.temporal(m))
                    return b.frame_idx("robustness", m, idx, **r)

                dfs.append(ck.get(f"robustness/{m}/{_bkey(idx)}", rob_block))
        tables["robustness"] = pd.concat(dfs, ignore_index=True)
    return tables, not_run


def infill_donors(b: Battery) -> torch.Tensor:
    """Infill donors of the battery's records from the NORM-only train bank (never the record itself)."""
    bank = donor_bank(make_splits(b.meta)["train"], b.meta, b.segs, load_signals())
    rr = np.array([rr_features(b.segs["rpeaks"][r]) for r in b.rows])
    return bank.donors(rr[:, 0], rr[:, 1].astype(int), exclude_ids=b.ids)


def _donors(donors, idx, strategy, x):
    return donors[idx].to(x.device) if strategy == "infill" else None


def run_thresholds(run: str) -> np.ndarray:
    """(C,) per-class thresholds of the run, chosen on its stored val_a predictions (P4.1 label-set rule)."""
    z = np.load(REPO_ROOT / "results" / "runs" / run / "preds_val_a.npz")
    return choose_thresholds(z["y"].astype(int), 1 / (1 + np.exp(-z["logits"])), ids=z["ids"])


def localization(b: Battery, args) -> tuple[pd.DataFrame | None, str]:
    """P6 on the subclass model's probe_val_sub maps; masks from the probe class names (LAFB = SCP code, D-016)."""
    if not args.sub_run:
        return None, "no --sub-run (R2)"
    split = b.split if b.split.endswith("_sub") else b.split + "_sub"  # probe_val -> probe_val_sub, M14 set likewise
    probes = json.loads((REPO_ROOT / "results" / "probe_ids.json").read_text())[split]
    cls_by_id = {int(i): c for i, c in probes}
    cfg, store, dfs = load_mask_config(), b.store, []
    for m in b.methods:
        if not store.path(args.sub_run, m, split).is_file():
            continue
        z = store.get(args.sub_run, m, split)
        ids = z["ids"][: args.n] if args.n else z["ids"]
        rows = rows_of(b.meta, ids)
        seg = torch.from_numpy(np.asarray(b.segs["seg"][rows]))
        sub = torch.from_numpy(np.asarray(b.segs["sub"][rows]))
        a = torch.from_numpy(z["group_time"][: len(ids)])
        names = np.array([cls_by_id[int(i)] for i in ids])
        kind = z["meta"]["kind"]
        for c in np.unique(names):
            sel = np.flatnonzero(names == c)
            mask = clinical_mask(c, seg[sel], sub[sel], cfg)
            dfs.append(
                pd.DataFrame(
                    {
                        "check": "localization",
                        "method": m,
                        "ecg_id": ids[sel],
                        "patient_id": b.meta.loc[ids[sel], "patient_id"].to_numpy(),
                        "class": c,
                        "coverage_ratio": coverage_ratio(a[sel], mask, kind),
                        "relevance_mass": relevance_mass(a[sel], mask, kind),
                        "relevance_rank": relevance_rank(a[sel], mask, kind),
                    }
                )
            )
    if not dfs:
        return None, f"no cached {split} attributions for {args.sub_run}"
    return pd.concat(dfs), ""


def aggregate(tables: dict[str, pd.DataFrame], prereg: dict) -> tuple[pd.DataFrame, dict]:
    """summary rows (check, method, metric, [strategy/level/class]) and the verdict dict."""
    p0 = prereg["P0"]
    bs = {"n": p0["bootstrap_n"], "seed": p0["bootstrap_seed"], "ci_level": p0["ci_level"]}
    rows, verdicts = [], {}

    def add(check, method, metric, df, higher_is_better, **keys):
        v = df[metric].to_numpy(float)
        med, lo, hi = median_ci(v, df["patient_id"].to_numpy(), **bs) if np.isfinite(v).any() else (np.nan,) * 3
        wc, wv = worst_class(v, df["class"].to_numpy(), higher_is_better)
        rows.append(
            {
                "check": check,
                "method": method,
                "metric": metric,
                **keys,
                **summarize(v),
                "median_ci_low": lo,
                "median_ci_high": hi,
                "worst_class": wc,
                "worst_class_median": wv,
            }
        )
        return med

    if "completeness" in tables and len(tables["completeness"]):
        for m, df in tables["completeness"].groupby("method"):
            add("completeness", m, "rel_delta", df, False)
            verdicts.setdefault(m, {})["P3.6"] = C.p36(df["rel_delta"].to_numpy(), prereg)
    if "mprt" in tables:
        crit = prereg["criteria"]["P2.1"]
        k_pass = len(crit["pass_after_blocks"])
        for m, df in tables["mprt"].groupby("method"):
            for step, d in df.groupby("step"):
                add("mprt", m, "spearman_abs", d, False, step=int(step), block=d["block"].iloc[0])
            step_pass = np.nanmedian(df.loc[df.step == k_pass, "spearman_abs"])
            step_all = np.nanmedian(df.loc[df.step == df.step.max(), "spearman_abs"])
            try:
                verdict, note = C.p21_with_note(step_pass, step_all, prereg)
                verdicts.setdefault(m, {})["P2.1"] = verdict
                if note:
                    verdicts[m]["P2.1_note"] = note
            except RuntimeError as e:
                verdicts.setdefault(m, {})["P2.1"] = f"undecided rule: {e}"
    for check, fn, cid in (("label", C.p22, "P2.2"), ("random_logit", C.p23, "P2.3")):
        if check in tables:
            for m, df in tables[check].groupby("method"):
                verdicts.setdefault(m, {})[cid] = fn(add(check, m, "spearman_abs", df, False), prereg)
    faithful: dict[str, dict[str, dict[str, bool]]] = {}
    for mode in ("deletion", "insertion"):
        if mode not in tables:
            continue
        for (m, s), df in tables[mode].groupby(["method", "strategy"]):
            add(mode, m, "auc", df, mode == "insertion", strategy=s)
            try:
                stat = C.p31_auc_stat()
            except RuntimeError as e:
                verdicts.setdefault(m, {})["P3.1"] = f"undecided rule: {e}"
                continue
            agg = {"mean": np.nanmean, "median": np.nanmedian}[stat]
            auc_m, auc_r = agg(df["auc"]), agg(df["auc_rand"])
            pair = (df["auc_rand"], df["auc"]) if mode == "deletion" else (df["auc"], df["auc_rand"])
            d, lo, hi = paired_diff_ci(*pair, df["patient_id"].to_numpy(), stat=stat, **bs)
            rel = C.relative_improvement(auc_m, auc_r, mode)
            rows.append(
                {
                    "check": f"P3.1_{mode}",
                    "method": m,
                    "metric": "rel_improvement",
                    "strategy": s,
                    "median": rel,
                    "median_ci_low": lo,
                    "median_ci_high": hi,
                    "n": int(df["valid"].sum()),
                    "n_nan": int((~df["valid"]).sum()),
                }
            )
            faithful.setdefault(m, {}).setdefault(s, {})[mode] = C.faithful_in_mode(rel, lo, prereg)
    if faithful:
        try:
            under = {m: {s: C.faithful_under(by) for s, by in fs.items()} for m, fs in faithful.items()}
            inform = C.informative_strategies(under, CONTROLS)
            verdicts["_P3.2_informative"] = inform
            for m, fs in under.items():
                verdicts.setdefault(m, {})["P3.1"] = fs
                verdicts[m]["P3.3"] = C.p33(fs, inform, prereg)
        except (RuntimeError, KeyError) as e:
            verdicts["_P3.1_P3.3"] = f"undecided rule: {e}"
    if "agreement" in tables and len(tables["agreement"]):
        ag = tables["agreement"]
        for (pair, level), df in ag.groupby(["method", "level"]):
            add("agreement", pair, "spearman", df, True, level=level)
        nc = ag[ag.both_non_control & ~ag.temporal]
        if len(nc):
            per = nc.groupby(["ecg_id", "level"])["spearman"].mean().unstack("level")
            pts = b_patients(nc, per.index)
            d1 = paired_diff_ci(per["group"], per["group_segment"], pts, stat="median", **bs)
            d2 = paired_diff_ci(per["group_segment"], per["time"], pts, stat="median", **bs)
            verdicts["_P5.1"] = {
                "verdict": C.p51(d1, d2),
                "group_minus_group_segment": d1,
                "group_segment_minus_time": d2,
            }
    for check in ("seed", "arch"):
        if check in tables and len(tables[check]):
            for m, df in tables[check].groupby("method"):
                med = add(check, m, "spearman", df, True)
                if check == "seed":
                    verdicts.setdefault(m, {})["P5.2"] = C.p52(med, prereg)
                else:
                    verdicts.setdefault(m, {})["P5.3"] = med
    if "localization" in tables:
        for m, df in tables["localization"].groupby("method"):
            meds = {}
            for c, d in df.groupby("class"):
                meds[c] = add("localization", m, "coverage_ratio", d, True, subclass=c)
                ci = rows[-1]["median"], rows[-1]["median_ci_low"], rows[-1]["median_ci_high"]
                verdicts.setdefault(m, {}).setdefault("P6.1", {})[c] = C.p61(ci, prereg)
                add("localization", m, "relevance_mass", d, True, subclass=c)
                add("localization", m, "relevance_rank", d, True, subclass=c)
            verdicts[m]["P6.2_worst_median_coverage"] = float(np.nanmin(list(meds.values())))
    for check, metric, hib in (
        ("complexity", "gini", True),
        ("complexity", "entropy", False),
        ("amplitude", "spearman", False),
    ):
        if check in tables:
            for m, df in tables[check].groupby("method"):
                med = add(check, m, metric, df, hib)
                if check == "amplitude":
                    flag = med > prereg["criteria"]["P4.2"]["flag_median_above"]
                    verdicts.setdefault(m, {})["P4.2_amplitude_tracking"] = bool(flag)
    if "robustness" in tables:
        for m, df in tables["robustness"].groupby("method"):
            add("robustness", m, "lle", df, False)
            add("robustness", m, "avg_sensitivity", df, False)
            rows[-1]["n_without_kept_copy"] = int((df["n_kept"] == 0).sum())
            verdicts.setdefault(m, {})["P4.1"] = p41_verdict(
                df["avg_sensitivity"].to_numpy(), prereg["criteria"]["P4.1"]["robust_median_below"]
            )
            if m == "random":  # seeded by (seed, ecg_id) only: A(x') = A(x), a reference, not evidence
                verdicts[m]["P4.1"] = "robust by construction (input-independent control), not evidence"
    return pd.DataFrame(rows), verdicts


def b_patients(df: pd.DataFrame, ecg_ids) -> np.ndarray:
    pid = df.drop_duplicates("ecg_id").set_index("ecg_id")["patient_id"]
    return pid.loc[list(ecg_ids)].to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--suite", required=True, choices=("core",))
    ap.add_argument("--methods", default="course,controls")
    ap.add_argument("--only", default=",".join(CORE_CHECKS))
    ap.add_argument(
        "--strategies",
        default=",".join(CORE_STRATEGIES),
        help="replacement strategies for deletion / insertion (D-039: infill only if its Q6 GPU time < 30 min)",
    )
    ap.add_argument("--n", type=int, default=None, help="first n pairs only (sanity battery); output marked partial")
    ap.add_argument("--shuffled-run")
    ap.add_argument("--seed-runs", type=lambda s: [x for x in s.split(",") if x])
    ap.add_argument("--arch-run")
    ap.add_argument("--sub-run")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--block", type=int, default=25, help="samples per checkpointed block")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"), help="cpu (default) or cuda (DGX)")
    ap.add_argument("--no-checkpoint", action="store_true", help="compute everything in memory (no resume)")
    ap.add_argument(
        "--store-root",
        type=lambda v: Path(v).resolve(),
        default=None,
        help="attribution store root (default results/xai)",
    )
    args = ap.parse_args()
    for r in [args.shuffled_run, args.arch_run, args.sub_run, *(args.seed_runs or [])]:
        if r:  # comparison models are explained / read on the same split: frozen-only on fold-10 probe sets too
            check_split_allowed(
                r, args.split + ("_sub" if r == args.sub_run and not args.split.endswith("_sub") else "")
            )
    only = set(args.only.split(","))
    unknown = only - set(CORE_CHECKS)
    if unknown:
        raise SystemExit(f"unknown checks {sorted(unknown)}; choose from {CORE_CHECKS}")
    check_label_checks_allowed(args.split, only)  # D-038: random_logit on fold-10 probe sets only after the unlock
    b = Battery(args.run, args.split, resolve_methods(args.methods), args.n, args.store_root, args.device)
    out = args.out / args.run / (args.split + (f"_n{args.n}" if args.n else ""))
    args.ckpt_dir = None if args.no_checkpoint else out / "_ckpt"
    if args.ckpt_dir is not None:
        meta = {
            "run": args.run,
            "split": args.split,
            "n": args.n,
            "block": args.block,
            "methods": b.methods,
            "only": sorted(only),
            "aux": [args.shuffled_run, args.seed_runs, args.arch_run, args.sub_run],
            "ids_sha256": hashlib.sha256(np.asarray(b.ids).tobytes()).hexdigest(),
        }
        mpath = args.ckpt_dir / "meta.json"
        if mpath.is_file() and json.loads(mpath.read_text()) != json.loads(json.dumps(meta)):
            raise SystemExit(f"{mpath} was written with other parameters; use the same command or a new --out")
        args.ckpt_dir.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(meta, indent=1) + "\n")
    tables, not_run = run_checks(b, only, args)
    summary, verdicts = aggregate(tables, C.load_prereg())
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        if len(df):
            df.to_parquet(out / f"{name}.parquet", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    info = {
        "run": args.run,
        "split": args.split,
        "n_pairs": int(len(b.ids)),
        "partial": args.n is not None,
        "methods": b.methods,
        "missing_methods": b.missing_methods,
        "not_run": not_run,
        "verdicts": verdicts,
        "runtime": runtime_info(args.device),
        "aux_runs": {
            "shuffled": args.shuffled_run,
            "seeds": args.seed_runs,
            "arch": args.arch_run,
            "sub": args.sub_run,
        },
    }
    (out / "verdicts.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    print(f"[xai_eval] {args.run} {args.split}: {len(tables)} checks, {len(not_run)} not run -> {out}")


if __name__ == "__main__":
    main()
