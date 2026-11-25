"""Salience-vs-reliance control (SPEC §10, PREREGISTRATION P7) on the R9 artefact models.

The artefact (``ecgxai.data.artifact.inject_spike``: electrode LL, 1 sample, 1.5 mV, 40 ms before each R peak) is
added to the same probe_val records the attributions are computed on. Ground truth for "the model uses the artefact"
is the intervention (dlogit = f_CD(x + artefact) - f_CD(x)), never the attribution. Per-sample arrays only;
aggregation and verdicts are separate. P7 does not say how the two seeds per rho combine; D-036 (fixed before any R9
result exists) makes it conjunctive, as the conflict rule of D-023: ``p7_verdicts`` gives the verdicts of one seed and
``p7_pooled`` combines them (same outcome in both seeds -> that outcome; different -> "inconclusive").
"""

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from ecgxai.data.artifact import inject_spike

P7_SEED_POOLING = "conjunctive"  # D-036


def artefact_versions(
    x: np.ndarray, rpeaks: list, amp_mv: float, electrode: str, offset_ms: int
) -> tuple[np.ndarray, np.ndarray]:
    """(N, 12, T) records with the spike and the (N, T) bool spike masks (same records, same R peaks)."""
    xs, masks = [], []
    for xi, rp in zip(x, rpeaks, strict=True):
        xa, m = inject_spike(xi, np.asarray(rp), amp_mv, electrode, offset_ms)
        xs.append(xa)
        masks.append(m)
    return np.stack(xs).astype(x.dtype), np.stack(masks)


def artefact_coverage_ratio(gt_map: torch.Tensor, spike_mask: np.ndarray, width: int = 1) -> np.ndarray:
    """(N,) CR = (share of abs(A) on the artefact samples +-``width``, all 7 groups) / (their share of the time axis).

    NaN for a record with no artefact sample or an all-zero map."""
    a = gt_map.detach().cpu().double().abs().numpy()  # (N, 7, T)
    m = spike_mask.astype(bool)
    dil = m.copy()
    for s in range(1, width + 1):
        dil[:, s:] |= m[:, :-s]
        dil[:, :-s] |= m[:, s:]
    tot = a.sum(axis=(1, 2))
    on = (a * dil[:, None, :]).sum(axis=(1, 2))
    frac = dil.mean(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((frac > 0) & (tot > 0), (on / tot) / frac, np.nan)


@torch.no_grad()
def dlogit(model: torch.nn.Module, x: torch.Tensor, x_art: torch.Tensor, cls: int, batch: int = 64) -> np.ndarray:
    """(N,) f_cls(x + artefact) - f_cls(x) on logits."""
    model.eval()
    out = []
    for k in range(0, len(x), batch):
        out.append((model(x_art[k : k + batch])[:, cls] - model(x[k : k + batch])[:, cls]).cpu())
    return torch.cat(out).numpy()


def p7_verdicts(per_rho: dict[float, dict], prereg: dict) -> dict:
    """P7.1-P7.3 of ONE seed from its per-rho summaries {rho: {"abs_dlogit_median", "cd_auroc_change", "cr": {method:
    (med, lo, hi)}, "pairs": {method: (cr array, abs dlogit array)}}}. Seeds are combined by ``p7_pooled``."""
    c1, c2, c3 = (prereg["criteria"][k] for k in ("P7.1", "P7.2", "P7.3"))
    r0, r9 = per_rho[0.0], per_rho[0.9]
    valid = (
        r0["abs_dlogit_median"] < c1["rho0_max_median_abs_dlogit"]
        and abs(r0["cd_auroc_change"]) < c1["rho0_max_cd_auroc_change"]
        and r9["abs_dlogit_median"] > c1["rho09_min_median_abs_dlogit"]
    )
    out = {"P7.1_valid": bool(valid)}
    for m in r0["cr"]:
        if not valid:
            out[m] = {"P7.2": "inconclusive", "P7.3": "inconclusive"}
            continue
        flagged = r0["cr"][m][1] > c2["cr_ci_lower_above"]
        meds = [per_rho[r]["cr"][m][0] for r in sorted(per_rho)]
        mono = all(b > a for a, b in zip(meds, meds[1:], strict=False))
        # pairs come from the same rows (same seed, record, method), so they are aligned by construction
        cr_all = np.concatenate([per_rho[r]["pairs"][m][0] for r in sorted(per_rho)])
        dl_all = np.concatenate([per_rho[r]["pairs"][m][1] for r in sorted(per_rho)])
        ok = np.isfinite(cr_all) & np.isfinite(dl_all)
        rho_s = spearmanr(cr_all[ok], dl_all[ok]).statistic if ok.sum() > 2 else np.nan
        tracks = bool(mono and np.isfinite(rho_s) and rho_s >= c3["min_spearman_cr_abs_dlogit"])
        out[m] = {
            "P7.2": "flagged" if flagged else "not flagged",
            "P7.3": "tracks" if tracks else "does not track",
            "spearman_cr_abs_dlogit": float(rho_s),
            "median_cr_by_rho": meds,
        }
    return out


def p7_pooled(per_seed: dict[int, dict]) -> dict:
    """Conjunctive seed combination (D-036) of ``p7_verdicts`` outputs {seed: verdicts}.

    P7.1: valid only if valid in every seed, invalid if invalid in every seed, else "inconclusive". P7.2 / P7.3 per
    method: the common outcome if every seed gives the same one, else "inconclusive"; "inconclusive" whenever the pooled
    P7.1 is not valid (the control did not work in every seed)."""
    vs = list(per_seed.values())
    if len(vs) < 2:
        raise ValueError("P7 pooling needs the verdicts of every seed (2 per rho)")
    v1 = {v["P7.1_valid"] for v in vs}
    out: dict = {
        "rule": "D-036 conjunctive",
        "seeds": sorted(per_seed),
        "P7.1_valid": True if v1 == {True} else (False if v1 == {False} else "inconclusive"),
    }
    methods = sorted(set.intersection(*[{k for k in v if k != "P7.1_valid"} for v in vs]))
    for m in methods:
        out[m] = {}
        for k in ("P7.2", "P7.3"):
            vals = {v[m][k] for v in vs}
            out[m][k] = vals.pop() if (out["P7.1_valid"] is True and len(vals) == 1) else "inconclusive"
        out[m]["per_seed"] = {s: {k: per_seed[s][m][k] for k in ("P7.2", "P7.3")} for s in per_seed}
    return out


def summarize_rho(df: pd.DataFrame, cd_auroc_change: float, median_ci) -> dict:
    """Per-rho summary from the per-sample table (columns method, cr, abs_dlogit, patient_id) of one or more seeds."""
    one = df.drop_duplicates(["seed", "ecg_id"])
    cr = {m: median_ci(d["cr"].to_numpy(), d["patient_id"].to_numpy()) for m, d in df.groupby("method")}
    return {
        "abs_dlogit_median": float(np.nanmedian(one["abs_dlogit"])),
        "cd_auroc_change": float(cd_auroc_change),
        "cr": cr,
        "pairs": {m: (d["cr"].to_numpy(), d["abs_dlogit"].to_numpy()) for m, d in df.groupby("method")},
    }


__all__ = [
    "artefact_versions",
    "artefact_coverage_ratio",
    "dlogit",
    "p7_verdicts",
    "p7_pooled",
    "summarize_rho",
    "P7_SEED_POOLING",
]
