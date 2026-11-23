"""Per-lead z-score normaliser fitted on train ids only (SPEC §2.3, §2.5; D-001)."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


def ids_sha256(ids: np.ndarray) -> str:
    """sha256 hex digest of the sorted ids as int64 bytes (order-independent fingerprint of a split)."""
    return hashlib.sha256(np.sort(np.asarray(ids)).astype(np.int64).tobytes()).hexdigest()


@dataclass
class Normalizer:
    """Per-lead z-score in mV.

    Attributes
    ----------
    mu, sigma : np.ndarray
        Shape (12,), mV, lead order ``LEADS``.
    fitted_on : str
        ``ids_sha256`` of the ids the statistics were computed on.
    """

    mu: np.ndarray
    sigma: np.ndarray
    fitted_on: str

    def apply(self, x: Tensor) -> Tensor:
        """(N, 12, T) mV -> (N, 12, T) z-scores, dtype of ``x``."""
        mu = torch.as_tensor(self.mu, dtype=x.dtype, device=x.device)[:, None]
        sigma = torch.as_tensor(self.sigma, dtype=x.dtype, device=x.device)[:, None]
        return (x - mu) / sigma

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps({"mu": self.mu.tolist(), "sigma": self.sigma.tolist(), "fitted_on": self.fitted_on}, indent=1)
        )

    @classmethod
    def load(cls, path: Path) -> "Normalizer":
        d = json.loads(path.read_text())
        return cls(np.asarray(d["mu"], dtype=np.float64), np.asarray(d["sigma"], dtype=np.float64), d["fitted_on"])


def fit_normalizer(x: np.ndarray, ids: np.ndarray, chunk: int = 1024) -> Normalizer:
    """Fit per-lead mean and std over records and time.

    Parameters
    ----------
    x : np.ndarray
        Shape (N, 12, T), mV: exactly the records of ``ids`` (e.g. ``cache[rows_of(train_ids)]``), may be a memmap.
    ids : np.ndarray
        Shape (N,), the ecg_ids of the rows of ``x`` (unique); hashed into ``fitted_on``.
    chunk : int
        Records per accumulation step (float64 accumulation).

    Returns
    -------
    Normalizer
    """
    ids = np.asarray(ids)
    if len(ids) != len(x):
        raise ValueError(f"{len(ids)} ids for {len(x)} records")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("ids must be unique")
    s = np.zeros(x.shape[1])
    s2 = np.zeros(x.shape[1])
    n = 0
    for k in range(0, len(x), chunk):
        b = np.asarray(x[k : k + chunk], dtype=np.float64)
        s += b.sum(axis=(0, 2))
        n += b.shape[0] * b.shape[2]
    mu = s / n
    for k in range(0, len(x), chunk):
        b = np.asarray(x[k : k + chunk], dtype=np.float64)
        s2 += ((b - mu[None, :, None]) ** 2).sum(axis=(0, 2))
    return Normalizer(mu=mu, sigma=np.sqrt(s2 / n), fitted_on=ids_sha256(ids))
