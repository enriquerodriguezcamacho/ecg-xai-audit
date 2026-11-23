"""Synthetic artefact for the salience-vs-reliance control (SPEC §2.3, R9): a one-sample spike on one electrode,
40 ms before each R peak, mapped to the leads so the limb identities hold.
"""

import numpy as np
import torch

from ecgxai.data.electrode_noise import ELECTRODES, FS, electrodes_to_leads
from ecgxai.data.splits import TEST_FOLD


def inject_spike(
    x: np.ndarray, r_peaks: np.ndarray, amp_mv: float = 1.5, electrode: str = "LL", offset_ms: int = 40
) -> tuple[np.ndarray, np.ndarray]:
    """Add the spike artefact.

    Parameters
    ----------
    x : np.ndarray
        (12, T) mV, ``LEADS`` order.
    r_peaks : np.ndarray
        R-peak samples at 100 Hz; spikes falling outside [0, T) are skipped.
    amp_mv, electrode, offset_ms
        Spike amplitude, electrode (``ELECTRODES``) and lead time before R.

    Returns
    -------
    x_with_spike : np.ndarray
        (12, T), dtype of ``x``.
    spike_mask : np.ndarray
        (T,) bool, True at spike samples.
    """
    t = x.shape[-1]
    idx = np.asarray(r_peaks, dtype=np.int64) - offset_ms * FS // 1000
    idx = idx[(idx >= 0) & (idx < t)]
    e = np.zeros((len(ELECTRODES), t))
    e[ELECTRODES.index(electrode), idx] = amp_mv
    mask = np.zeros(t, dtype=bool)
    mask[idx] = True
    d = electrodes_to_leads(torch.from_numpy(e)).numpy()
    out = x.copy()
    out[:, mask] = (x[:, mask] + d[:, mask]).astype(x.dtype)
    return out, mask


def assign_artifact(
    y_target: np.ndarray, rho: float, q: float = 0.3, seed: int = 0, *, folds: np.ndarray | None = None
) -> np.ndarray:
    """Which records carry the artefact: P(A=1 | y=1) = q + rho (1-q), P(A=1 | y=0) = q (1-rho).

    Parameters
    ----------
    y_target : np.ndarray
        (N,) bool/0-1 target label.
    rho : float
        Label-artefact correlation strength in [0, 1].
    folds : np.ndarray | None
        (N,) ``strat_fold`` of the records; when given, any fold-10 record raises (R9 assigns artefacts to train and
        val_a only, never by test labels). Callers in training code always pass it.

    Returns
    -------
    np.ndarray
        (N,) bool.
    """
    if folds is not None and (np.asarray(folds) == TEST_FOLD).any():
        raise ValueError("assign_artifact must not see test (fold 10) labels")
    y = np.asarray(y_target).astype(bool)
    p = np.where(y, q + rho * (1 - q), q * (1 - rho))
    return np.random.default_rng(seed).random(len(y)) < p
