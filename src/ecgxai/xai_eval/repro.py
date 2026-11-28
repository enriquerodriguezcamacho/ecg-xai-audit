"""CPU vs GPU reproducibility check with the tolerances fixed in D-035 (before any GPU result).

(1) Attributions, per run x method: r_i = max |A_gpu - A_cpu| / max |A_cpu| per sample over the (7, T) map; reproducible
if the 99th percentile of r is <= 1e-3 (saliency, ixg, gradcam1d, occlusion, controls) or <= 1e-2 (IG baselines,
SmoothGrad); IG samples whose retry decision differs between devices are counted separately and excluded.
(2) Store-only metrics: |median_gpu - median_cpu| <= 0.01 per (check, method, metric, level / subclass); the P3.6 and
P4.2 flags must coincide. Violations are reported, never fixed by re-running.
"""

import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

TOL_DETERMINISTIC, TOL_STOCHASTIC, TOL_METRIC = 1e-3, 1e-2, 0.01
STOCHASTIC_PREFIX = ("ig_", "smoothgrad")
STORE_ONLY = ("completeness", "agreement", "complexity", "amplitude", "localization", "seed", "arch")


def attribution_diff(cpu: dict, gpu: dict, method: str) -> dict:
    """Compare two AttributionStore entries of the same run, method and split."""
    if not np.array_equal(cpu["ids"], gpu["ids"]) or not np.array_equal(cpu["targets"], gpu["targets"]):
        raise ValueError(f"{method}: CPU and GPU stores hold different pairs")
    a, b = cpu["group_time"].astype(np.float64), gpu["group_time"].astype(np.float64)
    keep = np.ones(len(a), bool)
    n_retry_diff = 0
    if "extra_n_steps" in cpu and "extra_n_steps" in gpu:
        keep = cpu["extra_n_steps"] == gpu["extra_n_steps"]
        n_retry_diff = int((~keep).sum())
    scale = np.abs(a).reshape(len(a), -1).max(1)
    r = np.abs(a - b).reshape(len(a), -1).max(1) / np.maximum(scale, 1e-12)
    r = r[keep]
    tol = TOL_STOCHASTIC if method.startswith(STOCHASTIC_PREFIX) else TOL_DETERMINISTIC
    p99 = float(np.quantile(r, 0.99)) if len(r) else float("nan")
    return {
        "method": method,
        "n": int(len(a)),
        "n_retry_decision_differs": n_retry_diff,
        "p99_rel_diff": p99,
        "max_rel_diff": float(r.max()) if len(r) else float("nan"),
        "tolerance": tol,
        "reproducible": bool(np.isfinite(p99) and p99 <= tol),
    }


def metric_diff(summary_cpu: pd.DataFrame, summary_gpu: pd.DataFrame) -> pd.DataFrame:
    """Median differences of the store-only checks; key = check, method, metric and the optional level / subclass /
    strategy / step columns present in both summaries."""
    keys = [
        k
        for k in ("check", "method", "metric", "level", "subclass", "strategy", "step")
        if k in summary_cpu.columns and k in summary_gpu.columns
    ]
    c = summary_cpu[summary_cpu["check"].isin(STORE_ONLY)][keys + ["median"]]
    g = summary_gpu[summary_gpu["check"].isin(STORE_ONLY)][keys + ["median"]]
    m = c.merge(g, on=keys, suffixes=("_cpu", "_gpu"), how="inner")
    m["abs_diff"] = (m["median_cpu"] - m["median_gpu"]).abs()
    m["within_tolerance"] = m["abs_diff"].fillna(0) <= TOL_METRIC
    return m


def flag_diff(verdicts_cpu: dict, verdicts_gpu: dict) -> list[str]:
    """Methods whose P3.6 or P4.2 flag differs between devices."""
    out = []
    for m in sorted(set(verdicts_cpu) & set(verdicts_gpu)):
        if m.startswith("_"):
            continue
        for k in ("P3.6", "P4.2_amplitude_tracking"):
            if k in verdicts_cpu[m] and k in verdicts_gpu[m] and verdicts_cpu[m][k] != verdicts_gpu[m][k]:
                out.append(f"{m} {k}: cpu {verdicts_cpu[m][k]} vs gpu {verdicts_gpu[m][k]}")
    return out


def failure_detail(a_cpu: np.ndarray, a_gpu: np.ndarray, top: float = 0.1, near_zero: float = 0.01) -> dict:
    """Complementary, NOT pre-registered description of a CPU-vs-GPU map difference (D-042), per sample over the
    flattened (7, T) map: max / median absolute difference, Spearman of the two maps, overlap of the top-``top``
    elements by abs(A), and whether the elements that differ by more than 1e-3 of the sample max sit on near-zero
    attributions (abs(A_cpu) < ``near_zero`` x the sample max). Returns medians over samples plus the per-sample
    arrays."""
    from scipy.stats import spearmanr

    a = a_cpu.reshape(len(a_cpu), -1).astype(np.float64)
    b = a_gpu.reshape(len(a_gpu), -1).astype(np.float64)
    scale = np.maximum(np.abs(a).max(1, keepdims=True), 1e-12)
    d = np.abs(a - b)
    k = max(1, int(round(top * a.shape[1])))
    rho, overlap, share_nz_diff, share_nz_all = [], [], [], []
    for i in range(len(a)):
        rho.append(spearmanr(a[i], b[i]).statistic)
        ta, tb = set(np.argsort(-np.abs(a[i]))[:k]), set(np.argsort(-np.abs(b[i]))[:k])
        overlap.append(len(ta & tb) / k)
        nz = np.abs(a[i]) < near_zero * scale[i, 0]
        big = d[i] > 1e-3 * scale[i, 0]
        share_nz_all.append(nz.mean())
        share_nz_diff.append(nz[big].mean() if big.any() else np.nan)
    per = {
        "max_abs_diff": d.max(1),
        "median_abs_diff": np.median(d, 1),
        "max_abs_diff_rel_to_sample_max": (d / scale).max(1),
        "spearman": np.array(rho),
        "top_overlap": np.array(overlap),
        "share_near_zero_among_differing": np.array(share_nz_diff),
        "share_near_zero_overall": np.array(share_nz_all),
    }
    return {
        **{f"median_{k_}": float(np.nanmedian(v)) for k_, v in per.items()},
        "min_spearman": float(np.nanmin(rho)),
        "min_top_overlap": float(np.min(overlap)),
        "per_sample": per,
    }


CODE_PATHS = ("src", "scripts", "configs")


def git_code_diff(ref: str, sha: str, repo: Path) -> str | None:
    """``git diff --stat ref sha -- src scripts configs`` ("" = same code); None if a sha is unknown locally."""
    r = subprocess.run(["git", "diff", "--stat", ref, sha, "--", *CODE_PATHS], capture_output=True, text=True, cwd=repo)
    return r.stdout.strip() if r.returncode == 0 else None


def classify_shas(
    shas: dict[str, list[str]], ref: str, diff_fn: Callable[[str, str], str | None], queue_prefixes: tuple = ()
) -> dict:
    """Provenance of the recorded git shas {sha: [output paths]} against the DGX code sha ``ref``.

    "reference": sha == ref; "same code": only files outside src / scripts / configs changed (e.g. the DGX_STATUS
    commits that landed on master while run_all ran); "queue branch": different code, but every output is a queue
    stage (paths starting with one of ``queue_prefixes``, run from the feature-branch worktree, docs/dev/DGX_QUEUE.md);
    "code differs" / "unknown sha" otherwise -> ``ok`` False."""
    rows, ok = [], True
    for sha, paths in sorted(shas.items()):
        d = "" if sha == ref else diff_fn(ref, sha)
        if sha == ref:
            status = "reference"
        elif d is None:
            status = "unknown sha"
        elif d == "":
            status = "same code"
        elif queue_prefixes and all(p.startswith(queue_prefixes) for p in paths):
            status = "queue branch"
        else:
            status = "code differs"
        ok &= status in ("reference", "same code", "queue branch")
        rows.append({"sha": sha, "status": status, "n_outputs": len(paths), "examples": sorted(paths)[:3], "diff": d})
    return {"reference_sha": ref, "ok": bool(ok), "shas": rows}


__all__ = [
    "failure_detail",
    "attribution_diff",
    "metric_diff",
    "flag_diff",
    "classify_shas",
    "git_code_diff",
    "STORE_ONLY",
]
