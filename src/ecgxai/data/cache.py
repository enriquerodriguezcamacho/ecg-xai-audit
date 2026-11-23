"""Memory-mapped cache of PTB-XL at 100 Hz plus metadata, targets, quality flags and segments (SPEC §2.3).

data/processed/
  ptbxl100_mv.npy   float32 (N_all, 12, 1000), mV, LEADS order, rows in meta order (np.load(mmap_mode="r"))
  meta.parquet      one row per record (index ecg_id, column ``row``), targets y_<superclass>, sub_<subclass>
  segments.npz      seg (N_all, 6, 1000) bool, sub (N_all, 3, 1000) bool, rpeaks (object), source (N_all,) str
  normalizer.json   per-lead z-score fitted on the train ids of make_splits (hash of the ids inside)
"""

import json
import logging
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from ecgxai.data import RAW_PTBXL, REPO_ROOT, read_raw_record
from ecgxai.data.labels import SUPERCLASSES, load_metadata, load_scp, subdiag_targets, superdiag_targets
from ecgxai.data.normalization import fit_normalizer
from ecgxai.data.quality import quality_flags
from ecgxai.data.segments import segment_record
from ecgxai.data.splits import make_splits

PROCESSED = REPO_ROOT / "data" / "processed"
SIGNALS = "ptbxl100_mv.npy"
META = "meta.parquet"
SEGMENTS = "segments.npz"
NORMALIZER = "normalizer.json"
T = 1000
log = logging.getLogger(__name__)


def _read(filename: str) -> np.ndarray:
    return read_raw_record(filename, RAW_PTBXL)[0].astype(np.float32)


def build_cache(raw_root: Path = RAW_PTBXL, out_dir: Path = PROCESSED, workers: int = 4) -> dict:
    """Build every file of data/processed/ (refuses to overwrite an existing cache).

    Parameters
    ----------
    raw_root : Path
        PTB-XL 1.0.3 root.
    out_dir : Path
        Output directory (must not contain the cache yet).
    workers : int
        Processes used to read records and fiducials.

    Returns
    -------
    dict
        Summary (counts, dropped records, fallback rates) also written to ``out_dir/cache_summary.json``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = [n for n in (SIGNALS, META, SEGMENTS, NORMALIZER) if (out_dir / n).exists()]
    if existing:
        raise FileExistsError(f"cache files exist in {out_dir}: {existing}; use a fresh directory")
    meta = load_metadata(raw_root)
    scp = load_scp(raw_root)
    y = superdiag_targets(meta, scp)
    ysub, sub_names = subdiag_targets(meta, scp)
    q = quality_flags(meta)

    n = len(meta)
    sig = np.lib.format.open_memmap(out_dir / f"{SIGNALS}.tmp.npy", mode="w+", dtype=np.float32, shape=(n, 12, T))
    seg = np.zeros((n, 6, T), dtype=bool)
    sub = np.zeros((n, 3, T), dtype=bool)
    rpeaks = np.empty(n, dtype=object)
    source = np.empty(n, dtype=object)
    n_fb = np.zeros(n, dtype=np.int64)
    n_fb_p = np.zeros(n, dtype=np.int64)
    n_added = np.zeros(n, dtype=np.int64)
    n_beats = np.zeros(n, dtype=np.int64)
    with Pool(workers) as pool:
        for r, x in enumerate(pool.imap(_read, meta["filename_lr"].tolist(), chunksize=64)):
            sig[r] = x
        log.info("signals done")
        for r, (s, u, src, rp, nf) in enumerate(pool.imap(segment_record, meta.index.tolist(), chunksize=64)):
            seg[r], sub[r], source[r], rpeaks[r], (n_fb[r], n_fb_p[r], n_added[r]) = s, u, src, rp, nf
            n_beats[r] = len(rp)
    sig.flush()
    del sig
    (out_dir / f"{SIGNALS}.tmp.npy").rename(out_dir / SIGNALS)

    table = pd.DataFrame(index=meta.index)
    table["row"] = np.arange(n)
    for col in ("patient_id", "strat_fold", "age", "age_clipped", "sex", "sex_label", "age_bin", "filename_lr"):
        table[col] = meta[col]
    table = table.join(q)
    for k, c in enumerate(SUPERCLASSES):
        table[f"y_{c}"] = y[:, k].astype(bool)
    for k, c in enumerate(sub_names):
        table[f"sub_{c}"] = ysub[:, k].astype(bool)
    table["has_superclass"] = y.sum(axis=1) > 0
    table["seg_source"] = source.astype(str)
    table["n_beats"] = n_beats
    table["n_fallback_beats"] = n_fb
    table["n_partial_fallback_beats"] = n_fb_p
    table["n_detector_beats"] = n_added
    table.to_parquet(out_dir / META)
    np.savez_compressed(out_dir / SEGMENTS, seg=seg, sub=sub, rpeaks=rpeaks, source=source.astype(str))

    splits = make_splits(table)
    signals = load_signals(out_dir)
    train_rows = rows_of(table, splits["train"])
    norm = fit_normalizer(signals[train_rows], splits["train"])
    norm.save(out_dir / NORMALIZER)

    summary = {
        "n_records": n,
        "superclass_counts_before_drop": {c: int(y[:, k].sum()) for k, c in enumerate(SUPERCLASSES)},
        "n_dropped_no_superclass": int((~table["has_superclass"]).sum()),
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "subclasses": sub_names,
        "segments": {
            "records_fallback": int((table["seg_source"] == "fallback").sum()),
            "records_fallback_frac": round(float((table["seg_source"] == "fallback").mean()), 4),
            "beats_total": int(n_beats.sum()),
            "beats_fallback": int(n_fb.sum()),
            "beats_fallback_frac": round(float(n_fb.sum() / max(n_beats.sum(), 1)), 4),
            "beats_partial_fallback": int(n_fb_p.sum()),
            "beats_added_by_detector": int(n_added.sum()),
            "rule": "source=fallback iff an annotated beat lost its core; partial and edge beats counted (D-011)",
            "records_without_fiducials": int(sum(1 for i in meta.index if not _has_fid(i))),
        },
        "normalizer_fitted_on": norm.fitted_on,
    }
    (out_dir / "cache_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def _has_fid(ecg_id: int) -> bool:
    from ecgxai.data.segments import _fid_base

    return _fid_base(ecg_id, "global").with_suffix(".atr").exists()


def load_meta(processed: Path = PROCESSED) -> pd.DataFrame:
    """meta.parquet (index ecg_id, column ``row`` = row in the signal and segment arrays).

    Adds ``seg_fallback_frac`` = (core + partial fallback + detector-added beats) / beats: the share of beats with at
    least one SPEC fallback window, to be reported next to ``seg_source`` in localisation tables (D-011).
    """
    meta = pd.read_parquet(processed / META)
    any_fb = meta["n_fallback_beats"] + meta["n_partial_fallback_beats"] + meta["n_detector_beats"]
    meta["seg_fallback_frac"] = (any_fb / meta["n_beats"].clip(lower=1)).astype(float)
    return meta


def load_signals(processed: Path = PROCESSED) -> np.ndarray:
    """Read-only memmap of shape (N_all, 12, 1000), float32 mV, LEADS order."""
    return np.load(processed / SIGNALS, mmap_mode="r")


def load_segments(processed: Path = PROCESSED) -> dict[str, np.ndarray]:
    """segments.npz as a dict (seg, sub, rpeaks, source)."""
    with np.load(processed / SEGMENTS, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def rows_of(meta: pd.DataFrame, ids: np.ndarray) -> np.ndarray:
    """Row indices (int64) of the given ecg_ids in the cache arrays."""
    return meta.loc[np.asarray(ids), "row"].to_numpy(dtype=np.int64)
