"""EXPLORATORY, not pre-registered (D-044): localisation against a random map on the same record and with the same
lead-group aggregation as the method, so the limb-group bias of the pre-registered P6 coverage ratio cancels out.

uv run python scripts/posthoc_p6.py --split probe_val     (development, the report's [DEV] numbers)
uv run python scripts/posthoc_p6.py --split <fold-10 probe set>   (only if the unlock flag and results/final exist)

For each record, method and subclass mask: ratio = coverage ratio of the method / mean coverage ratio of N_RANDOM
seeded Gaussian maps (the generator of the `random` control, seeds 0..N_RANDOM-1 per ecg_id) aggregated with the
method's kind. Summary per subclass x method: median ratio, patient-bootstrap 95 % CI (P0), "above random" if the CI
lower bound > 1. Reads only written outputs: the subclass model's attribution stores (<split>_sub), the frozen probe
ids and the segment cache. Writes results/posthoc/p6_vs_random_<split>.csv (+ the per-record table as parquet).
It never runs the frozen evaluation and never reads fold-10 labels beyond the frozen probe class names the battery uses.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta, load_segments, rows_of
from ecgxai.leads import aggregate_groups
from ecgxai.xai.store import AttributionStore
from ecgxai.xai_eval.criteria import load_prereg
from ecgxai.xai_eval.localization import clinical_mask, coverage_ratio, load_mask_config
from ecgxai.xai_eval.stats import median_ci

RES = REPO_ROOT / "results"
R2 = "resnet1d_wang_subdiag_s0_597f401"
METHODS = ("saliency", "smoothgrad", "ixg", "ig_zero", "ig_lowpass", "ig_normbeat", "occlusion", "gradcam1d", "edge")
N_RANDOM = 20
DEV_SPLIT = "probe_val"


def check_gate(split: str, res: Path = RES) -> None:
    """Development split: always allowed. Any other (the fold-10 probe set): only after the human unlock and once the
    frozen evaluation has written results/final."""
    if split == DEV_SPLIT:
        return
    if not (res / "FINAL_EVAL_UNLOCKED").is_file() or not (res / "final" / "MANIFEST.json").is_file():
        raise SystemExit(f"{split}: only after the unlock and once results/final exists (D-044)")


def random_groups(ids: np.ndarray, shape: tuple[int, int], kind: str, seed: int) -> torch.Tensor:
    """(N, 7, T) random map of the `random` control generator (seed, ecg_id), aggregated like a method of ``kind``
    (temporal maps are scored at the temporal marginal, so they use the contribution aggregation)."""
    a = torch.stack([torch.from_numpy(np.random.default_rng([seed, int(i)]).standard_normal(shape)) for i in ids])
    return aggregate_groups(a.float(), "contribution" if kind == "temporal" else kind)


def ratios(a: torch.Tensor, kind: str, ids: np.ndarray, mask: torch.Tensor, n_random: int = N_RANDOM) -> np.ndarray:
    """(N,) coverage ratio of ``a`` divided by the mean coverage ratio of ``n_random`` random maps (same kind, mask)."""
    cr = coverage_ratio(a, mask, kind)
    ref = np.nanmean(
        [coverage_ratio(random_groups(ids, (12, a.shape[-1]), kind, s), mask, kind) for s in range(n_random)], axis=0
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ref > 0, cr / ref, np.nan)


def per_record(store: AttributionStore, split: str, meta: pd.DataFrame, segs: dict, n_random: int) -> pd.DataFrame:
    sub_split = split + "_sub"
    names = {int(i): c for i, c in json.loads((RES / "probe_ids.json").read_text())[sub_split]}
    cfg, out = load_mask_config(), []
    for m in METHODS:
        if not store.path(R2, m, sub_split).is_file():
            continue
        z = store.get(R2, m, sub_split)
        ids, kind = z["ids"], z["meta"]["kind"]
        rows = rows_of(meta, ids)
        seg = torch.from_numpy(np.asarray(segs["seg"][rows]))
        sub = torch.from_numpy(np.asarray(segs["sub"][rows]))
        a = torch.from_numpy(z["group_time"])
        cls = np.array([names[int(i)] for i in ids])
        for c in np.unique(cls):
            sel = np.flatnonzero(cls == c)
            mask = clinical_mask(c, seg[sel], sub[sel], cfg)
            out.append(
                pd.DataFrame(
                    {
                        "method": m,
                        "class": c,
                        "ecg_id": ids[sel],
                        "patient_id": meta.loc[ids[sel], "patient_id"].to_numpy(),
                        "coverage_ratio": coverage_ratio(a[sel], mask, kind),
                        "ratio_to_random": ratios(a[sel], kind, ids[sel], mask, n_random),
                    }
                )
            )
    return pd.concat(out, ignore_index=True)


def summarise(df: pd.DataFrame, p0: dict) -> pd.DataFrame:
    rows = []
    for (m, c), d in df.groupby(["method", "class"]):
        med, lo, hi = median_ci(
            d["ratio_to_random"].to_numpy(),
            d["patient_id"].to_numpy(),
            p0["bootstrap_n"],
            p0["bootstrap_seed"],
            p0["ci_level"],
        )
        rows.append(
            {
                "method": m,
                "class": c,
                "n": int(len(d)),
                "median_ratio_to_random": med,
                "ci_low": lo,
                "ci_high": hi,
                "above_random": bool(lo > 1),
                "median_coverage_ratio": float(d["coverage_ratio"].median()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--n-random", type=int, default=N_RANDOM)
    a = ap.parse_args()
    check_gate(a.split)
    df = per_record(AttributionStore(), a.split, load_meta(), load_segments(), a.n_random)
    summ = summarise(df, load_prereg()["P0"])
    out = RES / "posthoc"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / f"p6_vs_random_{a.split}_per_record.parquet", index=False)
    summ.to_csv(out / f"p6_vs_random_{a.split}.csv", index=False)
    print(summ.pivot_table(index="method", columns="class", values="median_ratio_to_random").round(2).to_string())
    print(f"[posthoc_p6] -> {out / f'p6_vs_random_{a.split}.csv'} (exploratory, D-044)")


if __name__ == "__main__":
    main()
