"""Probe sets (SPEC §2.4): chosen by true label only, written once to results/probe_ids.json."""

import hashlib
import json
import os

import numpy as np
import pandas as pd

from ecgxai.data import REPO_ROOT
from ecgxai.data.labels import LOCALISATION_LOGIT, LOCALISATION_SUBCLASSES, code_targets

PROBE_PATH = REPO_ROOT / "results" / "probe_ids.json"
PATHOLOGIES = ("MI", "STTC", "CD", "HYP")
N_PROBE = {"probe_val": 25, "probe_test": 50}
N_PROBE_SUB = {"probe_val_sub": 15, "probe_test_sub": 30}
N_RANK = 500


def with_code_targets(meta: pd.DataFrame, raw_meta: pd.DataFrame, code_map: dict[str, str]) -> pd.DataFrame:
    """Copy of ``meta`` with a bool column ``code_<name>`` per single-code localisation target (D-016).

    Parameters
    ----------
    meta : pd.DataFrame
        Cache metadata (index ecg_id).
    raw_meta : pd.DataFrame
        ``load_metadata`` output covering every ecg_id of ``meta``.
    code_map : dict[str, str]
        Target name -> SCP code (``LOCALISATION_CODE_TARGETS``).

    Returns
    -------
    pd.DataFrame
        ``meta`` plus one bool column ``code_<name>`` per entry of ``code_map`` (rows in ``meta`` order).
    """
    clash = [n for n in code_map if f"sub_{n}" in meta.columns]
    if clash:
        raise ValueError(f"code targets {clash} clash with diagnostic subclasses of the same name")
    missing = meta.index.difference(raw_meta.index)
    if len(missing):
        raise ValueError(f"{len(missing)} ecg_ids missing from raw metadata")
    y = code_targets(raw_meta.loc[meta.index], tuple(code_map.values()))
    out = meta.copy()
    for k, name in enumerate(code_map):
        out[f"code_{name}"] = y[:, k].astype(bool)
    return out


def probe_targets(pairs: list, classes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """ecg_ids and model-output indices of probe pairs; refuses to drop any pair silently.

    A probe class maps to the model output of the same name, or through ``LOCALISATION_LOGIT`` (D-016: LAFB ->
    LAFB/LPFB on the subclass model).

    Parameters
    ----------
    pairs : list
        [[ecg_id, class], ...] of one probe set.
    classes : list[str]
        Output names of the model, in logit order.

    Returns
    -------
    ids : np.ndarray
        (P,) int64 ecg_ids, pair order kept.
    targets : np.ndarray
        (P,) int64 logit index per pair.
    """
    missing = sorted({c for _, c in pairs if c not in classes and LOCALISATION_LOGIT.get(c) not in classes})
    if missing:
        raise ValueError(f"probe classes {missing} have no output in {classes}")
    ids = np.array([int(i) for i, _ in pairs], dtype=np.int64)
    targets = np.array([classes.index(c if c in classes else LOCALISATION_LOGIT[c]) for _, c in pairs], dtype=np.int64)
    return ids, targets


def target_column(meta: pd.DataFrame, name: str) -> str:
    """Column holding the localisation target ``name``: ``sub_<name>`` (subclass) or ``code_<name>`` (D-016)."""
    for col in (f"sub_{name}", f"code_{name}"):
        if col in meta.columns:
            return col
    raise ValueError(f"{name!r} is not a diagnostic subclass nor a code target (see docs/decisions.md D-016)")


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
        Cache metadata with y_<superclass> and sub_<subclass> columns (index ecg_id), plus code_<name> columns for
        single-code localisation targets (``with_code_targets``, D-016).
    splits : dict[str, np.ndarray]
        Output of ``make_splits``.
    subclasses : tuple[str, ...]
        Localisation targets; each must be a diagnostic subclass or a code_<name> column.
    seed : int
        Seed of ``np.random.default_rng``.

    Returns
    -------
    dict
        Keys probe_val, probe_test, probe_val_sub, probe_test_sub ([[ecg_id, class], ...]), rank_val, seed, sha256.
    """
    unknown = [s for s in subclasses if f"sub_{s}" not in meta.columns and f"code_{s}" not in meta.columns]
    if unknown:
        raise ValueError(f"{unknown} is not a diagnostic subclass nor a code target (see docs/decisions.md D-016)")
    # one independent stream per key: val draws never depend on test labels (within a *_sub key the subclass order
    # matters, since records are kept distinct across subclasses)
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
            col = target_column(m, cls)
            pairs += [[i, cls] for i in _draw(rng, m.index[m[col]].to_numpy(), N_PROBE_SUB[key], used)]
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
