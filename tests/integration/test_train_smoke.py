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
    "shuffle_labels": {"data": {"shuffle_labels": True}},
    "remove_segment": {"data": {"remove_segment": "QRS"}},
    "min_likelihood": {"data": {"min_likelihood": 50.0}},
    "artifact": {"artifact": {"enabled": True, "rho": 0.9}},
    "bandpass": {"preprocess": {"bandpass": [0.5, 40.0]}},
    "no_early_stopping_last": {"train": {"early_stopping": {"enabled": False}, "checkpoint": "last"}},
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
