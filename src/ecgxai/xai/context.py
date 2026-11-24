"""Train-derived inputs of the explainers (SmoothGrad noise scale, NORM beat template), computed on train ids only and
cached with the hash of the ids they saw."""

import json

import numpy as np

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta, load_segments, load_signals, rows_of
from ecgxai.data.normalization import ids_sha256
from ecgxai.data.splits import make_splits
from ecgxai.leads import LEADS
from ecgxai.xai.ig_baselines import norm_beat_template

CACHE = REPO_ROOT / "results" / "xai" / "_train_stats.npz"
NOISE_FRAC = 0.1  # SPEC §8.2 SmoothGrad: sigma = 0.1 x median lead-I std (train)
BEAT_OFFSET, BEAT_LEN = 25, 65  # template window [R - 250 ms, R + 400 ms) = SPEC fallback P onset to T offset
N_TEMPLATE_RECORDS = 2000  # NORM-only train records sampled (seed 0) for the median beat


def build_context(ids, rows, model, stats: dict, rpeaks, seed: int):
    """XAIContext of one batch: ids (B,), signal rows (B,), the run's model (train mean from its normaliser),
    ``train_stats()`` and the segments' R-peak list (indexed by row)."""
    from ecgxai.xai.base import XAIContext

    return XAIContext(
        ids=np.asarray(ids),
        train_mean_mv=model.mu[:, 0].detach().cpu().numpy(),
        noise_lead1_std_mv=stats["noise_lead1_std_mv"],
        normbeat_template=stats["normbeat_template"],
        normbeat_offset=int(stats["normbeat_offset"]),
        rpeaks=[rpeaks[j] for j in rows],
        seed=seed,
    )


def train_stats() -> dict:
    """{noise_lead1_std_mv, normbeat_template (8, 65), normbeat_offset, train_ids_sha256, template_ids_sha256}."""
    meta = load_meta()
    train = make_splits(meta)["train"]
    if CACHE.is_file():
        with np.load(CACHE) as z:
            d = {k: z[k] for k in z.files}
        info = json.loads(str(d.pop("meta")))
        if info["train_ids_sha256"] != ids_sha256(train):
            raise RuntimeError(f"{CACHE} was computed on other train ids; move it away and recompute")
        return {**info, "normbeat_template": d["normbeat_template"]}
    sig = load_signals()
    rows = rows_of(meta, train)
    lead1_std = np.array([np.asarray(sig[r, LEADS.index("I")]).std() for r in rows])
    m = meta.loc[train]
    norm_only = m.index[m["y_NORM"] & ~m[["y_MI", "y_STTC", "y_CD", "y_HYP"]].any(axis=1)].to_numpy()
    pick = np.sort(
        np.random.default_rng(0).choice(norm_only, size=min(N_TEMPLATE_RECORDS, len(norm_only)), replace=False)
    )
    tpl = norm_beat_template(sig, rows_of(meta, pick), load_segments()["rpeaks"], BEAT_OFFSET, BEAT_LEN)
    info = {
        "noise_lead1_std_mv": float(NOISE_FRAC * np.median(lead1_std)),
        "normbeat_offset": BEAT_OFFSET,
        "median_lead1_std_mv": float(np.median(lead1_std)),
        "train_ids_sha256": ids_sha256(train),
        "template_ids_sha256": ids_sha256(pick),
    }
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, normbeat_template=tpl, meta=json.dumps(info))
    return {**info, "normbeat_template": tpl}
