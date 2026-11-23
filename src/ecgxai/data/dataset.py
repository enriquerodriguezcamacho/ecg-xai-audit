"""Torch dataset over the memory-mapped cache (SPEC §2.3, §2.5)."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ecgxai.data.cache import PROCESSED, load_meta, load_signals, rows_of
from ecgxai.leads import LEADS


class ECGDataset(torch.utils.data.Dataset):
    """Records of ``ids`` in mV with targets and sample weights.

    Parameters
    ----------
    ids : np.ndarray
        (N,) ecg_ids.
    targets : np.ndarray
        (N, C) targets aligned with ``ids``.
    crop_len : int | None
        Random crop length in samples (training); None returns the full 10 s record (evaluation, XAI).
    augment : Callable | None
        Applied to the (12, T) mV tensor before lead selection; must be None for evaluation datasets.
    leads : tuple[str, ...]
        Lead names to return, selected by name from ``LEADS``.
    transform : Callable | None
        Applied after lead selection (e.g. a segment-removal intervention).
    sample_weights : np.ndarray | None
        (N,) weights; ones when None.
    record_transform : Callable | None
        ``f(x (12, 1000) mV tensor, row) -> (12, 1000)`` applied to the full record before cropping (band-pass,
        segment removal, artefact injection; SPEC §5 options).
    processed : Path
        Cache directory.
    """

    def __init__(
        self,
        ids: np.ndarray,
        targets: np.ndarray,
        crop_len: int | None,
        *,
        augment: Callable | None,
        leads: tuple[str, ...] = LEADS,
        transform: Callable | None = None,
        sample_weights: np.ndarray | None = None,
        record_transform: Callable | None = None,
        processed: Path = PROCESSED,
    ) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self.targets = np.asarray(targets, dtype=np.float32)
        if len(self.targets) != len(self.ids):
            raise ValueError("targets must align with ids")
        self.crop_len = crop_len
        self.augment = augment
        self.lead_idx = [LEADS.index(lead) for lead in leads]
        self.transform = transform
        self.weights = (
            np.ones(len(self.ids), np.float32) if sample_weights is None else np.asarray(sample_weights, np.float32)
        )
        self.record_transform = record_transform
        self.processed = processed
        self.rows = rows_of(load_meta(processed), self.ids)
        self._signals: np.ndarray | None = None  # opened lazily in each worker

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor, Tensor]:
        """Returns x (L, crop_len or 1000) float32 mV, y (C,) float32, w () float32."""
        if self._signals is None:
            self._signals = load_signals(self.processed)
        x = torch.from_numpy(np.array(self._signals[self.rows[i]], dtype=np.float32))
        if self.record_transform is not None:
            x = self.record_transform(x, int(self.rows[i]))
        if self.crop_len is not None:
            start = int(torch.randint(0, x.shape[-1] - self.crop_len + 1, ()).item())
            x = x[:, start : start + self.crop_len]
        if self.augment is not None:
            x = self.augment(x)
        x = x[self.lead_idx]
        if self.transform is not None:
            x = self.transform(x)
        return x, torch.from_numpy(self.targets[i]), torch.tensor(self.weights[i])
