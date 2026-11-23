"""Record-level transforms for the SPEC §5 data options, applied to the full (12, 1000) mV record before cropping.

All of them act on the 8 independent leads (or are linear and lead-wise), so the limb identities are preserved.
"""

from collections.abc import Callable, Sequence

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt
from torch import Tensor

from ecgxai.data.artifact import inject_spike
from ecgxai.perturb import replace_u

FS = 100
BANDPASS_ORDER = 2  # Butterworth order for the R8 band-pass arm (zero-phase, so effective order 4)

RecordTransform = Callable[[Tensor, int], Tensor]


class Bandpass:
    """Zero-phase Butterworth band-pass on every lead (linear and lead-wise, so the limb identities hold)."""

    def __init__(self, low_hz: float, high_hz: float) -> None:
        self.sos = butter(BANDPASS_ORDER, [low_hz, high_hz], btype="band", fs=FS, output="sos")

    def __call__(self, x: Tensor, row: int) -> Tensor:
        return torch.from_numpy(sosfiltfilt(self.sos, x.numpy().astype(np.float64), axis=-1).astype(np.float32))


class SegmentRemoval:
    """Remove one wave from every beat by linear interpolation across it on the independent leads (R10)."""

    def __init__(self, wave_mask: np.ndarray, train_mean_mv: np.ndarray) -> None:
        self.wave_mask = wave_mask  # (N_all, T) bool for the wave, rows of the cache
        self.mu = torch.as_tensor(train_mean_mv, dtype=torch.float32)

    def __call__(self, x: Tensor, row: int) -> Tensor:
        m = torch.from_numpy(np.asarray(self.wave_mask[row]))[None, None, :].expand(1, 8, -1)
        return replace_u(x[None], m, "interp", train_mean_mv=self.mu)[0]


class ArtifactSpike:
    """Inject the spike artefact (SPEC §2.3) into the rows assigned by ``assign_artifact``."""

    def __init__(self, rows: Sequence[int], rpeaks: np.ndarray, amp_mv: float, electrode: str, offset_ms: int) -> None:
        self.rows = set(int(r) for r in rows)
        self.rpeaks, self.amp, self.electrode, self.offset = rpeaks, amp_mv, electrode, offset_ms

    def __call__(self, x: Tensor, row: int) -> Tensor:
        if row not in self.rows:
            return x
        out, _ = inject_spike(x.numpy(), self.rpeaks[row], self.amp, self.electrode, self.offset)
        return torch.from_numpy(out)


class Compose:
    def __init__(self, transforms: Sequence[RecordTransform]) -> None:
        self.transforms = list(transforms)

    def __call__(self, x: Tensor, row: int) -> Tensor:
        for t in self.transforms:
            x = t(x, row)
        return x
