"""Wave segments at 100 Hz from ECGDeli fiducials (PTB-XL+), with R-relative fallback windows (SPEC §2.3).

ECGDeli annotations (Pilia et al. 2021, SoftwareX; distributed in PTB-XL+, Strodthoff et al. 2023) are 500 Hz wfdb
files whose event type is stored in ``aux_note`` (M1, docs/decisions.md). The ``global`` file equals the per-beat median
of the 12 per-lead files (checked in M2: 193/193 records within 0.5 samples), so it is used as the consensus.
"""

from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, filtfilt, find_peaks

from ecgxai.data import RAW_PTBXL, RAW_PTBXL_PLUS, read_raw_record
from ecgxai.leads import INDEPENDENT, LEADS

WAVES: tuple[str, ...] = ("P", "PR", "QRS", "ST", "T", "TP")
SUBWINDOWS: tuple[str, ...] = ("QRS_onset", "QRS_early", "QRS_terminal")
FS = 100
FS_FIDUCIAL = 500  # measured in M1
T_DEFAULT = 1000
FIDUCIAL_DIR = RAW_PTBXL_PLUS / "fiducial_points" / "ecgdeli"
EVENTS = {
    "P_on": "p-wave onset",
    "P_off": "p-wave offset",
    "QRS_on": "QRS onset",
    "R": "R peak",
    "QRS_off": "QRS offset",
    "T_on": "t-wave onset",
    "T_off": "t-wave offset",
}
MIN_P_MS = 20  # a P wave shorter than this is an ECGDeli placeholder (seen on beats cut by the record start)
MIN_T_MS = 40  # same for T (the last annotated beat has T_on, T_off = 4998, 5000 at 500 Hz)
EDGE_GAP_MS = 300  # detected R peaks this far outside the annotated span are unannotated edge beats
SUB_MS = 40  # QRS_onset / QRS_terminal length
# SPEC §2.3 fallback windows, samples at 100 Hz relative to R
FALLBACK = {"P_on": -25, "P_off": -12, "QRS_on": -6, "QRS_off": 6, "T_on": 20, "T_off": 40}

Beat = dict[str, int]


def fallback_beat(r: int) -> Beat:
    """Beat with the SPEC fallback windows around an R peak at 100 Hz (P, PR, QRS, ST, T; rest TP)."""
    return {"R": int(r), **{k: int(r) + v for k, v in FALLBACK.items()}, "fallback": 1, "fallback_part": 1}


def paint_beats(beats: list[Beat], t: int = T_DEFAULT) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint wave masks and QRS sub-windows from beats given in 100 Hz samples.

    Intervals are half-open: P [P_on, P_off), PR [P_off, QRS_on), QRS [QRS_on, QRS_off), ST [QRS_off, T_on),
    T [T_on, T_off); painted in the order PR, ST, P, T, QRS so that QRS wins any overlap; the rest is TP.
    Sub-windows: QRS_onset [QRS_on, QRS_on + 40 ms), QRS_early [QRS_on, R], QRS_terminal [QRS_off - 40 ms, QRS_off),
    each intersected with the QRS mask.

    Parameters
    ----------
    beats : list[dict[str, int]]
        Keys P_on, P_off, QRS_on, R, QRS_off, T_on, T_off (100 Hz samples, may fall outside [0, t)).
    t : int
        Record length.

    Returns
    -------
    seg : np.ndarray
        (6, t) bool in ``WAVES`` order; every sample is in exactly one wave.
    sub : np.ndarray
        (3, t) bool in ``SUBWINDOWS`` order.
    """
    code = np.full(t, WAVES.index("TP"), dtype=np.int8)
    order = (("PR", "P_off", "QRS_on"), ("ST", "QRS_off", "T_on"), ("P", "P_on", "P_off"), ("T", "T_on", "T_off"))
    for wave, a, b in (*order, ("QRS", "QRS_on", "QRS_off")):
        for beat in beats:
            lo, hi = max(beat[a], 0), min(beat[b], t)
            if hi > lo:
                code[lo:hi] = WAVES.index(wave)
    seg = code[None, :] == np.arange(len(WAVES))[:, None]
    sub = np.zeros((len(SUBWINDOWS), t), dtype=bool)
    n = SUB_MS * FS // 1000
    for beat in beats:
        for k, (lo, hi) in enumerate(
            (
                (beat["QRS_on"], beat["QRS_on"] + n),
                (beat["QRS_on"], beat["R"] + 1),
                (beat["QRS_off"] - n, beat["QRS_off"]),
            )
        ):
            lo, hi = max(lo, 0), min(hi, t)
            if hi > lo:
                sub[k, lo:hi] = True
    sub &= seg[WAVES.index("QRS")][None, :]
    return seg, sub


def _fid_base(ecg_id: int, kind: str) -> Path:
    return FIDUCIAL_DIR / f"{(ecg_id // 1000) * 1000:05d}" / f"{ecg_id:05d}_points_{kind}"


def read_events(ecg_id: int, kind: str = "global") -> np.ndarray | None:
    """ECGDeli events of one record as a (n_beats, 7) int array at 500 Hz in ``EVENTS`` order.

    Returns None when the file is missing or the event counts differ (beats cannot be paired).
    The k-th occurrence of each event belongs to beat k (ECGDeli writes all events for every beat).
    """
    base = _fid_base(ecg_id, kind)
    if not base.with_suffix(".atr").exists():
        return None
    ann = wfdb.rdann(str(base), "atr")
    if int(ann.fs) != FS_FIDUCIAL:
        raise ValueError(f"{base}: fs {ann.fs} != {FS_FIDUCIAL}")
    notes = np.asarray(ann.aux_note)
    cols = [ann.sample[notes == name] for name in EVENTS.values()]
    if len({len(c) for c in cols}) != 1:
        return None
    return np.stack(cols, axis=1).astype(np.int64)


def beats_from_events(ev: np.ndarray, t: int = T_DEFAULT) -> list[Beat]:
    """Convert 500 Hz events to 100 Hz beats, falling back per beat part (D-011).

    Core (QRS, ST) uses ECGDeli when QRS_on < R < QRS_off and R < T_on < T_off; otherwise the whole beat gets the SPEC
    fallback windows around its R peak (``fallback`` = 1). P uses ECGDeli when P_on < P_off < R and the P wave lasts
    >= 20 ms; T uses ECGDeli when it lasts >= 40 ms and ends before the record end. Otherwise only that wave takes the
    SPEC offsets (``fallback_part`` = 1): ECGDeli writes placeholders for waves cut by the record start (P = 1-3
    samples) and end (T_on, T_off = 4998, 5000). Small P/QRS and QRS/T overlaps (p99 2 samples at 100 Hz) are
    resolved by painting QRS last.

    Parameters
    ----------
    ev : np.ndarray
        (n_beats, 7) events at 500 Hz in ``EVENTS`` order.
    t : int
        Record length at 100 Hz.
    """
    div = FS_FIDUCIAL // FS
    min_p = MIN_P_MS * FS_FIDUCIAL // 1000
    min_t = MIN_T_MS * FS_FIDUCIAL // 1000
    end = t * div - 2  # T_off at or beyond this sample is the end-of-record placeholder
    keys = list(EVENTS)
    beats: list[Beat] = []
    for row in ev:
        e = dict(zip(keys, row.tolist(), strict=True))
        r100 = int(round(e["R"] / div))
        core_ok = e["QRS_on"] < e["R"] < e["QRS_off"] and e["R"] < e["T_on"] < e["T_off"]
        if not core_ok:
            beats.append(fallback_beat(r100))
            continue
        beat = {k: int(round(v / div)) for k, v in e.items()} | {"fallback": 0, "fallback_part": 0}
        if not (e["P_on"] < e["P_off"] < e["R"] and e["P_off"] - e["P_on"] >= min_p):
            beat |= {"P_on": r100 + FALLBACK["P_on"], "P_off": r100 + FALLBACK["P_off"], "fallback_part": 1}
        if e["T_off"] - e["T_on"] < min_t or e["T_off"] >= end:
            beat |= {"T_on": r100 + FALLBACK["T_on"], "T_off": r100 + FALLBACK["T_off"], "fallback_part": 1}
        beats.append(beat)
    return beats


def detect_r_peaks(x: np.ndarray, fs: int = FS) -> np.ndarray:
    """Simple R-peak detector for records without fiducials (energy of the band-passed independent leads).

    Parameters
    ----------
    x : np.ndarray
        (12, T) mV in ``LEADS`` order.

    Returns
    -------
    np.ndarray
        Sample indices at ``fs``; validated against ECGDeli R peaks in tests/data/test_segments.py.
    """
    b, a = butter(2, [5 / (fs / 2), 15 / (fs / 2)], btype="band")
    u = np.stack([x[LEADS.index(lead)] for lead in INDEPENDENT])
    energy = (np.diff(filtfilt(b, a, u, axis=-1), axis=-1, prepend=0.0) ** 2).sum(axis=0)
    peaks, _ = find_peaks(energy, height=0.2 * np.percentile(energy, 99.5), distance=int(0.3 * fs))
    # refine to the largest absolute deflection of the summed independent leads within +-50 ms
    w = int(0.05 * fs)
    mag = np.abs(filtfilt(b, a, u, axis=-1)).sum(axis=0)
    return np.array([max(p - w, 0) + int(np.argmax(mag[max(p - w, 0) : p + w + 1])) for p in peaks], dtype=np.int64)


def _raw_filename(ecg_id: int) -> str:
    return f"records100/{(ecg_id // 1000) * 1000:05d}/{ecg_id:05d}_lr"


def segment_masks(ecg_id: int, t: int = T_DEFAULT) -> tuple[np.ndarray, np.ndarray, str]:
    """Wave masks of one record.

    Returns
    -------
    seg : np.ndarray
        (6, t) bool, ``WAVES`` order, partition of time.
    sub : np.ndarray
        (3, t) bool, ``SUBWINDOWS`` order.
    source : str
        "ecgdeli" if every beat has valid core (QRS/ST/T) fiducials, else "fallback" (D-011).
    """
    seg, sub, source, _, _ = segment_record(ecg_id, t)
    return seg, sub, source


def segment_record(
    ecg_id: int, t: int = T_DEFAULT
) -> tuple[np.ndarray, np.ndarray, str, np.ndarray, tuple[int, int, int]]:
    """``segment_masks`` plus R peaks (100 Hz) and beat counts (core fallback, partial fallback, detector-added).

    ECGDeli leaves the last beat(s) of many records unannotated; R peaks from ``detect_r_peaks`` that lie more than
    ``EDGE_GAP_MS`` before the first or after the last annotated R peak are added as fallback beats (D-011). They do
    not change ``source``, which reflects the annotated beats only.
    """
    x, _ = read_raw_record(_raw_filename(ecg_id), RAW_PTBXL)
    detected = detect_r_peaks(x)
    ev = read_events(ecg_id)
    if ev is not None and len(ev) == 0:
        ev = None  # an empty annotation file is treated as missing fiducials
    n_added = 0
    if ev is None:
        beats = [fallback_beat(r) for r in detected]
    else:
        beats = beats_from_events(ev, t)
        gap = EDGE_GAP_MS * FS // 1000
        r_ann = [b["R"] for b in beats]
        extra = [int(r) for r in detected if r < min(r_ann) - gap or r > max(r_ann) + gap]
        n_added = len(extra)
        beats = sorted(beats + [fallback_beat(r) for r in extra], key=lambda b: b["R"])
    seg, sub = paint_beats(beats, t)
    n_core = sum(b["fallback"] for b in beats) - n_added
    n_part = sum(b["fallback_part"] for b in beats if not b["fallback"])
    source = "fallback" if ev is None or n_core > 0 else "ecgdeli"
    rpeaks = np.array([b["R"] for b in beats if 0 <= b["R"] < t], dtype=np.int64)
    return seg, sub, source, rpeaks, (n_core, n_part, n_added)


def r_peaks(ecg_id: int) -> np.ndarray:
    """R-peak sample indices at 100 Hz (ECGDeli plus detector-added edge beats, or the detector alone)."""
    return segment_record(ecg_id)[3]


def global_vs_lead_median(ecg_id: int) -> float | None:
    """Max |global - median over the 12 lead files| over all events and beats, in 500 Hz samples (None if unpaired)."""
    g = read_events(ecg_id, "global")
    if g is None:
        return None
    per = [read_events(ecg_id, f"lead_{lead}") for lead in LEADS]
    if any(p is None or p.shape != g.shape for p in per):
        return None
    return float(np.abs(np.median(np.stack(per), axis=0) - g).max())
