"""Training smoke tests (M5): a 1-batch dry run for every config option and a 1-epoch run on 200 records."""

import copy
import time
from pathlib import Path

import pytest
import yaml

from ecgxai.config import load_config, validate_dict

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "configs" / "train" / "pilot.yaml"

pytestmark = pytest.mark.data

OPTIONS = {
    "leads_subset": {"data": {"leads": ["I", "II", "V2"]}},
    "augment": {"data": {"augment": "electrode_noise"}},
    "sample_weights": {"data": {"sample_weights": "sex_age_inverse"}},
    "r4_shuffled_last": {
        "data": {"shuffle_labels": True},
        "optim": {"epochs": 15},
        "train": {"early_stopping": {"enabled": False}, "checkpoint": "last"},
    },
    "remove_segment": {"data": {"remove_segment": "QRS"}},
    "min_likelihood": {"data": {"min_likelihood": 50.0}},
    "artifact": {"artifact": {"enabled": True, "rho": 0.9}},
    "bandpass": {"preprocess": {"bandpass": [0.5, 40.0]}},
    "early_stopping_on": {"train": {"early_stopping": {"enabled": True}}},
    "subdiag": {"task": "subdiag"},
    "xresnet": {"model": {"arch": "xresnet1d50", "kernel_size": 5, "widen": 0.25}},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def test_config_rejects_unknown_and_missing_keys() -> None:
    raw = yaml.safe_load(PILOT.read_text())
    validate_dict(raw)
    with pytest.raises(ValueError, match="unknown"):
        validate_dict(_merge(raw, {"data": {"typo_key": 1}}))
    broken = copy.deepcopy(raw)
    del broken["optim"]["lr"]
    with pytest.raises(ValueError, match="missing"):
        validate_dict(broken)
    with pytest.raises(ValueError):
        validate_dict(_merge(raw, {"data": {"leads": ["III"]}}))  # derived limb lead


@pytest.mark.parametrize("option", list(OPTIONS))
def test_dry_run_every_option(option: str, tmp_path: Path) -> None:
    from ecgxai.train.loop import train

    raw = _merge(yaml.safe_load(PILOT.read_text()), OPTIONS[option])
    raw["output_root"] = str(tmp_path)
    cfg = validate_dict(raw)
    info = train(cfg, seed=0, dry_run=True, allow_dirty=True)
    assert info["dry_run"] and info["loss"] > 0 and not Path(info["out_dir"]).exists()


def test_one_epoch_smoke_200_records(tmp_path: Path) -> None:
    from ecgxai.train.loop import train

    raw = _merge(yaml.safe_load(PILOT.read_text()), {"optim": {"epochs": 1}, "train": {"num_workers": 2}})
    raw["output_root"] = str(tmp_path)
    t0 = time.time()
    info = train(validate_dict(raw), seed=0, dry_run=False, allow_dirty=True, limit_train=200, limit_eval=200)
    assert time.time() - t0 < 180
    out = Path(info["out_dir"])
    for name in (
        "config.yaml",
        "model.safetensors",
        "normalizer.json",
        "history.csv",
        "metrics_val.json",
        "preds_val_a.npz",
        "preds_val_b.npz",
        "run.json",
    ):
        assert (out / name).is_file(), name
    with pytest.raises(FileExistsError):  # never overwrite a run_id
        train(validate_dict(raw), seed=0, dry_run=False, allow_dirty=True, limit_train=200, limit_eval=200)


def test_load_config_file() -> None:
    cfg = load_config(PILOT)
    assert cfg.model.arch == "resnet1d_wang" and cfg.optim.epochs == 10


def test_artifact_only_on_train_and_val_a() -> None:
    from ecgxai.data.cache import PROCESSED, load_meta
    from ecgxai.data.normalization import Normalizer
    from ecgxai.data.splits import make_splits
    from ecgxai.train.loop import _record_transforms, targets
    from ecgxai.train.transforms import ArtifactSpike

    cfg = validate_dict(_merge(yaml.safe_load(PILOT.read_text()), {"artifact": {"enabled": True, "rho": 0.9}}))
    meta = load_meta()
    s = make_splits(meta)
    ids = {k: s[k][:50] for k in ("train", "val_a", "val_b")}
    y_all, _ = targets(cfg, meta)
    tfs = _record_transforms(cfg, meta, ids, y_all, Normalizer.load(PROCESSED / "normalizer.json"), seed=0)
    has = {k: v is not None and any(isinstance(t, ArtifactSpike) for t in v.transforms) for k, v in tfs.items()}
    assert has == {"train": True, "val_a": True, "val_b": False}


def test_config_r4_only_combination() -> None:
    raw = yaml.safe_load(PILOT.read_text())
    with pytest.raises(ValueError, match="label-randomisation"):
        validate_dict(_merge(raw, {"train": {"checkpoint": "last"}}))
    with pytest.raises(ValueError, match="label-randomisation"):
        validate_dict(_merge(raw, {"data": {"shuffle_labels": True}}))
    ok = _merge(
        raw,
        {
            "data": {"shuffle_labels": True},
            "optim": {"epochs": 15},
            "train": {"early_stopping": {"enabled": False}, "checkpoint": "last"},
        },
    )
    validate_dict(ok)
