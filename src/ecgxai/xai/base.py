"""Explanation protocol (SPEC §8.1)."""

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import torch
from torch import Tensor, nn

Kind = Literal["contribution", "sensitivity", "temporal"]


@dataclass
class Explanation:
    """One method's explanation of a batch.

    Attributes
    ----------
    method : str
    kind : {"contribution", "sensitivity", "temporal"}
    native : Tensor
        (N, 12, T), (N, 7, T) or (N, 1, T): the method's own output.
    group_time : Tensor
        (N, 7, T) float32: the common map used by every evaluation (``ecgxai.leads.GROUPS`` order).
    extra : dict
        Per-record diagnostics (e.g. IG convergence delta), arrays of length N.
    """

    method: str
    kind: Kind
    native: Tensor
    group_time: Tensor
    extra: dict = field(default_factory=dict)


@dataclass
class XAIContext:
    """Record- and train-level inputs some explainers need (all computed on train or from the record itself).

    Attributes
    ----------
    ids : np.ndarray
        (N,) ecg_ids of the batch (random control seeded per id).
    train_mean_mv : np.ndarray
        (12,) per-lead train mean (``Normalizer.mu``), replacement value of occlusion / interp edge cases.
    noise_lead1_std_mv : float
        SmoothGrad noise: lead-I noise std = 0.1 x median train lead-I std (computed by ``scripts/run_xai.py``).
    normbeat_template : np.ndarray
        (8, L) median NORM-only train beat on the independent leads.
    normbeat_offset : int
        Samples of the template before the R peak.
    rpeaks : list[np.ndarray]
        R peaks (100 Hz) of each record.
    seed : int
    """

    ids: np.ndarray
    train_mean_mv: np.ndarray
    noise_lead1_std_mv: float
    normbeat_template: np.ndarray
    normbeat_offset: int
    rpeaks: list
    seed: int = 0

    def subset(self, mask: np.ndarray) -> "XAIContext":
        """Context of the records where ``mask`` (N,) bool is True; record-aligned fields (ids, rpeaks) follow."""
        mask = np.asarray(mask, bool)
        if mask.shape != (len(self.ids),):
            raise ValueError(f"mask shape {mask.shape} != ({len(self.ids)},)")
        keep = np.flatnonzero(mask)
        return replace(self, ids=np.asarray(self.ids)[keep], rpeaks=[self.rpeaks[i] for i in keep])


def target_logits(model: nn.Module, x: Tensor, targets: Tensor) -> Tensor:
    """(N,) logits of each record's target class."""
    return model(x)[torch.arange(len(x), device=x.device), targets.to(x.device)]
