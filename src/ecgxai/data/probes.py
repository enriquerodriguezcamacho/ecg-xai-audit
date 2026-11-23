"""Probe sets (SPEC §2.4): chosen by true label only, written once to results/probe_ids.json."""

import hashlib
import json
import os

import numpy as np
import pandas as pd

from ecgxai.data import REPO_ROOT
from ecgxai.data.labels import LOCALISATION_SUBCLASSES

PROBE_PATH = REPO_ROOT / "results" / "probe_ids.json"
PATHOLOGIES = ("MI", "STTC", "CD", "HYP")
N_PROBE = {"probe_val": 25, "probe_test": 50}
N_PROBE_SUB = {"probe_val_sub": 15, "probe_test_sub": 30}
N_RANK = 500


def _draw(rng: np.random.Generator, candidates: np.ndarray, n: int, used: set[int]) -> list[int]:
    pool = np.array(sorted(set(candidates.tolist()) - used), dtype=np.int64)
    take = sorted(rng.choice(pool, size=min(n, len(pool)), replace=False).tolist()) if len(pool) else []
    used.update(take)
    return [int(i) for i in take]


def build_probes(
    meta: pd.DataFrame,
    splits: dict[str, np.ndarray],
    subclasses: tuple[str, ...] = LOCALISATION_SUBCLASSES,
    seed: int = 0,
) -> dict:
    """Build all probe sets (pure; does not write).

    probe_val / probe_test: 25 / 50 label-positive records for each of MI, STTC, CD, HYP plus 25 / 50 NORM-only records
    (pathology-free NORM), from val_a / test; records distinct within a set. probe_val_sub / probe_test_sub: up to
    15 / 30 positives per localisation subclass, distinct within a set. rank_val: 500 random val_a records.

    Parameters
    ----------
    meta : pd.DataFrame
        Cache metadata with y_<superclass> and sub_<subclass> columns (index ecg_id).
    splits : dict[str, np.ndarray]
        Output of ``make_splits``.
    subclasses : tuple[str, ...]
        Localisation subclasses; each must be a diagnostic subclass.
    seed : int
        Seed of ``np.random.default_rng``.

    Returns
    -------
    dict
        Keys probe_val, probe_test, probe_val_sub, probe_test_sub ([[ecg_id, class], ...]), rank_val, seed, sha256.
    """
    unknown = [s for s in subclasses if f"sub_{s}" not in meta.columns]
    if unknown:
        raise ValueError(f"{unknown} is not a diagnostic subclass (see docs/decisions.md, M1 subclasses row)")
    # one independent stream per key: val draws do not depend on test labels or on the subclass list
    keys = ("probe_val", "probe_test", "probe_val_sub", "probe_test_sub", "rank_val")
    rngs = dict(
        zip(keys, (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(len(keys))), strict=True)
    )
    out: dict = {}
    for key, split in (("probe_val", "val_a"), ("probe_test", "test")):
        m = meta.loc[splits[split]]
        rng = rngs[key]
        used: set[int] = set()
        pairs = []
        for cls in PATHOLOGIES:
            pairs += [[i, cls] for i in _draw(rng, m.index[m[f"y_{cls}"]].to_numpy(), N_PROBE[key], used)]
        norm_only = m["y_NORM"] & ~m[[f"y_{c}" for c in PATHOLOGIES]].any(axis=1)
        pairs += [[i, "NORM"] for i in _draw(rng, m.index[norm_only].to_numpy(), N_PROBE[key], used)]
        out[key] = pairs
    for key, split in (("probe_val_sub", "val_a"), ("probe_test_sub", "test")):
        m = meta.loc[splits[split]]
        rng = rngs[key]
        used = set()
        pairs = []
        for cls in subclasses:
            pairs += [[i, cls] for i in _draw(rng, m.index[m[f"sub_{cls}"]].to_numpy(), N_PROBE_SUB[key], used)]
        out[key] = pairs
    out["rank_val"] = sorted(int(i) for i in rngs["rank_val"].choice(splits["val_a"], size=N_RANK, replace=False))
    out["seed"] = seed
    out["sha256"] = probe_sha256(out)
    return out


def probe_sha256(p: dict) -> str:
    """sha256 of the canonical JSON of every key except ``sha256``."""
    body = {k: v for k, v in p.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_probes(p: dict) -> None:
    """Write results/probe_ids.json once and make it read-only; refuses to overwrite."""
    if PROBE_PATH.exists():
        raise FileExistsError(f"{PROBE_PATH} exists and is frozen (SPEC §2.4)")
    PROBE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROBE_PATH.write_text(json.dumps(p, indent=1) + "\n")
    os.chmod(PROBE_PATH, 0o444)
