"""Wave segments from ECGDeli fiducials with fallback windows (SPEC §2.3)."""

import numpy as np
import pytest

from ecgxai.data import RAW_PTBXL_PLUS
from ecgxai.data.segments import (
    SUBWINDOWS,
    WAVES,
    fallback_beat,
    global_vs_lead_median,
    paint_beats,
)

T = 1000


def _train_ids() -> np.ndarray:
    """Folds 1-8 ecg_ids from the raw CSV (design checks never sample validation or test records)."""
    import pandas as pd

    from ecgxai.data import RAW_PTBXL

    meta = pd.read_csv(RAW_PTBXL / "ptbxl_database.csv", usecols=["ecg_id", "strat_fold"])
    return meta.loc[meta["strat_fold"].between(1, 8), "ecg_id"].to_numpy()


def _wave(seg: np.ndarray, name: str) -> np.ndarray:
    return seg[WAVES.index(name)]


def test_fallback_windows_match_spec() -> None:
    beat = fallback_beat(500)
    seg, sub = paint_beats([beat], T)
    idx = lambda m: np.flatnonzero(m).tolist()  # noqa: E731
    assert idx(_wave(seg, "P")) == list(range(475, 488))
    assert idx(_wave(seg, "PR")) == list(range(488, 494))
    assert idx(_wave(seg, "QRS")) == list(range(494, 506))
    assert idx(_wave(seg, "ST")) == list(range(506, 520))
    assert idx(_wave(seg, "T")) == list(range(520, 540))
    assert idx(sub[SUBWINDOWS.index("QRS_onset")]) == list(range(494, 498))
    assert idx(sub[SUBWINDOWS.index("QRS_early")]) == list(range(494, 501))
    assert idx(sub[SUBWINDOWS.index("QRS_terminal")]) == list(range(502, 506))


def test_partition_and_qrs_priority() -> None:
    # T onset before QRS offset (seen in ECGDeli output): the overlap goes to QRS
    beat = {"P_on": 100, "P_off": 110, "QRS_on": 115, "R": 120, "QRS_off": 126, "T_on": 124, "T_off": 160}
    seg, sub = paint_beats([beat, fallback_beat(10), fallback_beat(995)], T)
    assert seg.shape == (6, T) and seg.dtype == bool and sub.shape == (3, T)
    assert (seg.sum(axis=0) == 1).all()
    assert _wave(seg, "QRS")[124:126].all() and not _wave(seg, "T")[124:126].any()
    assert not (sub & ~_wave(seg, "QRS")[None]).any()


@pytest.mark.skipif(not RAW_PTBXL_PLUS.is_dir(), reason="raw PTB-XL+ absent")
def test_global_is_median_of_leads() -> None:
    """The ECGDeli global file is used as the per-beat consensus: it must equal the median of the 12 lead files."""
    rng = np.random.default_rng(0)
    ids = rng.choice(_train_ids(), size=200, replace=False)
    diffs = [d for d in (global_vs_lead_median(int(i)) for i in ids) if d is not None]
    assert len(diffs) >= 190
    assert np.percentile(diffs, 99) <= 2.5, np.percentile(diffs, 99)  # samples at 500 Hz (<= 5 ms)


@pytest.mark.data
def test_cached_segments_partition_every_sample() -> None:
    from ecgxai.data.cache import load_meta, load_segments

    s = load_segments()
    meta = load_meta()
    seg, sub, source = s["seg"], s["sub"], s["source"]
    assert seg.shape == (len(meta), 6, T) and sub.shape == (len(meta), 3, T)
    assert (seg.sum(axis=1) == 1).all()
    assert not (sub & ~seg[:, WAVES.index("QRS")][:, None]).any()
    assert set(np.unique(source)) <= {"ecgdeli", "fallback"}
    assert (source == "fallback").mean() < 0.5


@pytest.mark.skipif(not RAW_PTBXL_PLUS.is_dir(), reason="raw PTB-XL+ absent")
def test_r_detector_against_ecgdeli() -> None:
    """The fallback R detector (used for records without fiducials) agrees with ECGDeli R peaks within 50 ms."""
    from ecgxai.data import read_raw_record
    from ecgxai.data.segments import FS_FIDUCIAL, _raw_filename, detect_r_peaks, read_events

    rng = np.random.default_rng(1)
    tp = fn = fp = 0
    for i in rng.choice(_train_ids(), size=200, replace=False):
        ev = read_events(int(i))
        if ev is None:
            continue
        ref = np.round(ev[:, 3] / (FS_FIDUCIAL // 100)).astype(int)
        det = detect_r_peaks(read_raw_record(_raw_filename(int(i)))[0])
        d = np.abs(ref[:, None] - det[None, :]) if len(det) else np.full((len(ref), 1), 99)
        hit_ref = d.min(axis=1) <= 5
        hit_det = d.min(axis=0) <= 5
        tp += int(hit_ref.sum())
        fn += int((~hit_ref).sum())
        fp += int((~hit_det).sum()) if len(det) else 0
    sens, ppv = tp / (tp + fn), tp / (tp + fp)
    assert sens >= 0.95 and ppv >= 0.95, (sens, ppv)


def test_p_only_fallback_keeps_fiducial_core() -> None:
    """A placeholder P (2 samples at 500 Hz, beat cut by the record start) falls back for P only (D-011)."""
    from ecgxai.data.segments import beats_from_events

    # P_on, P_off, QRS_on, R, QRS_off, T_on, T_off at 500 Hz; P_off > QRS_on on beat 2 is a rounding-level overlap
    ev = np.array([[1, 3, 20, 50, 90, 86, 166], [300, 360, 362, 400, 440, 500, 600]])
    b0, b1 = beats_from_events(ev)
    assert b0["fallback"] == 0 and b0["fallback_part"] == 1
    assert (b0["QRS_on"], b0["QRS_off"], b0["T_off"]) == (4, 18, 33) and b0["P_on"] == 10 - 25
    assert b1["fallback"] == 0 and b1["fallback_part"] == 0
    seg, _ = paint_beats([b0, b1], T)
    assert (seg.sum(axis=0) == 1).all()


def test_t_placeholder_at_record_end_falls_back() -> None:
    """The last annotated beat has T_on, T_off = 4998, 5000 at 500 Hz: only T falls back, ST does not run to the end."""
    from ecgxai.data.segments import beats_from_events

    (b,) = beats_from_events(np.array([[4083, 4161, 4189, 4225, 4255, 4998, 5000]]))
    assert b["fallback"] == 0 and b["fallback_part"] == 1
    assert (b["T_on"], b["T_off"]) == (845 + 20, 845 + 40)
    seg, _ = paint_beats([b], T)
    assert not _wave(seg, "ST")[870:].any()


@pytest.mark.skipif(not RAW_PTBXL_PLUS.is_dir(), reason="raw PTB-XL+ absent")
def test_unannotated_edge_beat_is_added() -> None:
    """ecg_id 974: ECGDeli stops at R = 845 (100 Hz); the visible beat at ~939 gets a fallback QRS."""
    from ecgxai.data.segments import segment_record

    seg, _, source, rpeaks, (n_core, _, n_added) = segment_record(974)
    assert n_added >= 1 and n_core == 0 and source == "ecgdeli"
    assert any(abs(r - 939) <= 3 for r in rpeaks)
    assert _wave(seg, "QRS")[933:945].any()
