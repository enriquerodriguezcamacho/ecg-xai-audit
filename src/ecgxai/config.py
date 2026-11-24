"""Training configuration (SPEC §5): YAML validated by dataclasses. Every key is required (no hidden defaults); unknown
keys are rejected. CLI: ``python -m ecgxai.config validate <config.yaml> [...]``.
"""

import sys
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_type_hints

import yaml

from ecgxai.leads import INDEPENDENT

TASKS = ("superdiag", "subdiag")
ARCHS = ("resnet1d_wang", "xresnet1d50")
AUGMENTS = ("none", "electrode_noise")
WEIGHTS = ("none", "sex_age_inverse")
SEGMENTS = ("none", "P", "PR", "QRS", "ST", "T", "TP")


@dataclass(frozen=True)
class ModelConfig:
    arch: str
    kernel_size: int | None = None  # xresnet1d50 only
    widen: float | None = None  # xresnet1d50 only


@dataclass(frozen=True)
class DataConfig:
    crop_len: int
    leads: Any  # "all" or a list of INDEPENDENT leads
    augment: str
    min_likelihood: float
    sample_weights: str
    shuffle_labels: bool
    remove_segment: str


@dataclass(frozen=True)
class OptimConfig:
    name: str
    lr: float
    weight_decay: float
    schedule: str
    pct_start: float
    epochs: int
    batch_size: int


@dataclass(frozen=True)
class EarlyStoppingConfig:
    enabled: bool
    patience: int
    min_delta: float
    start_epoch: int


@dataclass(frozen=True)
class TrainSection:
    seed: int
    select_metric: str
    deterministic: bool
    num_workers: int
    early_stopping: EarlyStoppingConfig
    checkpoint: str


@dataclass(frozen=True)
class ArtifactConfig:
    enabled: bool
    rho: float
    q: float
    target: str
    amp_mv: float
    electrode: str
    offset_ms: int


@dataclass(frozen=True)
class PreprocessConfig:
    bandpass: Any  # "none" or [low_hz, high_hz]


@dataclass(frozen=True)
class TrainConfig:
    name: str
    task: str
    model: ModelConfig
    data: DataConfig
    optim: OptimConfig
    train: TrainSection
    artifact: ArtifactConfig
    preprocess: PreprocessConfig
    output_root: str

    @property
    def leads(self) -> tuple[str, ...] | None:
        """Lead subset, or None for all 12 leads."""
        return None if self.data.leads == "all" else tuple(self.data.leads)


def _build(cls, raw: Any, path: str):
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping, got {type(raw).__name__}")
    hints = get_type_hints(cls)
    names = {f.name for f in fields(cls)}
    unknown = set(raw) - names
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    kwargs = {}
    for f in fields(cls):
        optional = type(None) in get_args(hints[f.name])
        if f.name not in raw:
            if optional:
                continue
            raise ValueError(f"{path}: missing key {f.name!r}")
        t = hints[f.name]
        v = raw[f.name]
        kwargs[f.name] = _build(t, v, f"{path}.{f.name}") if is_dataclass(t) else v
    return cls(**kwargs)


def _check(cfg: TrainConfig) -> None:
    def need(ok: bool, msg: str) -> None:
        if not ok:
            raise ValueError(msg)

    need(cfg.task in TASKS, f"task must be one of {TASKS}")
    need(cfg.model.arch in ARCHS, f"model.arch must be one of {ARCHS}")
    if cfg.model.arch == "resnet1d_wang":
        need(cfg.model.kernel_size is None and cfg.model.widen is None, "kernel_size/widen apply to xresnet1d50 only")
    need(
        cfg.data.leads == "all"
        or (
            isinstance(cfg.data.leads, list)
            and cfg.data.leads
            and all(lead in INDEPENDENT for lead in cfg.data.leads)
            and len(set(cfg.data.leads)) == len(cfg.data.leads)
        ),
        f"data.leads must be 'all' or a list of distinct INDEPENDENT leads {INDEPENDENT}",
    )
    need(cfg.data.augment in AUGMENTS, f"data.augment must be one of {AUGMENTS}")
    need(cfg.data.sample_weights in WEIGHTS, f"data.sample_weights must be one of {WEIGHTS}")
    need(cfg.data.remove_segment in SEGMENTS, f"data.remove_segment must be one of {SEGMENTS}")
    need(isinstance(cfg.data.shuffle_labels, bool), "data.shuffle_labels must be a bool")
    need(0 < cfg.data.crop_len <= 1000, "data.crop_len must be in (0, 1000]")
    need(cfg.optim.name == "adamw" and cfg.optim.schedule == "onecycle", "optim: only adamw + onecycle (SPEC §6)")
    need(cfg.optim.epochs >= 1 and cfg.optim.batch_size >= 1, "optim.epochs / batch_size must be >= 1")
    need(cfg.train.select_metric == "val_a_macro_auroc", "train.select_metric must be val_a_macro_auroc")
    need(cfg.train.checkpoint in ("best", "last"), "train.checkpoint must be best or last")
    need(
        cfg.preprocess.bandpass == "none"
        or (isinstance(cfg.preprocess.bandpass, list) and len(cfg.preprocess.bandpass) == 2),
        "preprocess.bandpass must be 'none' or [low, high]",
    )
    need(cfg.artifact.target in ("NORM", "MI", "STTC", "CD", "HYP"), "artifact.target must be a superclass")
    if cfg.data.shuffle_labels or cfg.train.checkpoint == "last":  # SPEC §6: R4 only
        if cfg.name == R4B_NAME:  # D-031: exploratory memorisation run, not pre-registered
            need(
                cfg.data.shuffle_labels
                and cfg.train.checkpoint == "last"
                and not cfg.train.early_stopping.enabled
                and 15 <= cfg.optim.epochs <= 200
                and cfg.optim.weight_decay == 0.0
                and cfg.data.crop_len == 1000
                and cfg.data.augment == "none",
                f"{R4B_NAME}: shuffled labels, last checkpoint, no early stopping, 15-200 epochs, no weight decay, "
                "full 10 s records, no augmentation",
            )
        else:
            need(
                cfg.data.shuffle_labels
                and cfg.train.checkpoint == "last"
                and not cfg.train.early_stopping.enabled
                and cfg.optim.epochs == 15,
                "checkpoint: last is for the label-randomisation run only (shuffle_labels, early stopping off, "
                "15 epochs)",
            )
    need(0 <= cfg.artifact.rho <= 1 and 0 <= cfg.artifact.q <= 1, "artifact.rho / q in [0, 1]")


R4B_NAME = "resnet1d_wang_superdiag_shuffled_memorize"  # exploratory R4b (D-031)


def validate_dict(raw: dict) -> TrainConfig:
    """Build and check a TrainConfig from a parsed YAML mapping (raises ValueError with the offending key)."""
    cfg = _build(TrainConfig, raw, "config")
    _check(cfg)
    return cfg


def load_config(path: Path | str) -> TrainConfig:
    """Read and validate a YAML training config."""
    return validate_dict(yaml.safe_load(Path(path).read_text()))


def to_dict(cfg: Any) -> Any:
    """Plain dict (for config.yaml in the run directory); optional keys that are None are left out."""
    if is_dataclass(cfg):
        return {f.name: to_dict(getattr(cfg, f.name)) for f in fields(cfg) if getattr(cfg, f.name) is not None}
    return cfg


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[0] != "validate":
        print("usage: python -m ecgxai.config validate <config.yaml> [...]")
        return 2
    status = 0
    for p in argv[1:]:
        try:
            cfg = load_config(p)
            print(f"OK   {p} ({cfg.name}, {cfg.task}, {cfg.model.arch})")
        except (ValueError, OSError) as e:
            print(f"FAIL {p}: {e}")
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
