"""Config rules for the label-randomisation runs: R4 (pre-registered, 15 epochs) and R4b (exploratory, D-031)."""

from pathlib import Path

import pytest
import yaml

from ecgxai.config import R4B_NAME, validate_dict

ROOT = Path(__file__).resolve().parents[2]
R4 = ROOT / "configs" / "train" / "grid" / "resnet1d_wang_superdiag_shuffled.yaml"
R4B = ROOT / "configs" / "train" / "exploratory" / "resnet1d_wang_superdiag_shuffled_memorize.yaml"


def _raw(p: Path) -> dict:
    return yaml.safe_load(p.read_text())


def test_r4_and_r4b_configs_validate() -> None:
    assert validate_dict(_raw(R4)).optim.epochs == 15
    c = validate_dict(_raw(R4B))
    assert c.name == R4B_NAME and c.optim.epochs == 100 and c.optim.weight_decay == 0.0 and c.data.crop_len == 1000


def test_r4_keeps_the_pre_registered_rule() -> None:
    raw = _raw(R4)
    raw["optim"]["epochs"] = 100
    with pytest.raises(ValueError, match="15 epochs"):
        validate_dict(raw)


@pytest.mark.parametrize(
    "path, value",
    [(("optim", "weight_decay"), 0.01), (("data", "crop_len"), 250), (("optim", "epochs"), 300)],
)
def test_r4b_exception_is_narrow(path, value) -> None:
    raw = _raw(R4B)
    raw[path[0]][path[1]] = value
    with pytest.raises(ValueError, match=R4B_NAME):
        validate_dict(raw)
