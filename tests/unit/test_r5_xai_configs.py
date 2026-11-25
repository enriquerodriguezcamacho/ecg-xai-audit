"""XAI-chosen R5 subsets from a lead ranking (SPEC §11.1)."""

import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import make_r5_xai_configs as M  # noqa: E402


def test_subsets_in_independent_order_and_validation() -> None:
    s = M.xai_subsets(["V2", "II", "I", "V1", "V4", "V5", "V3", "V6"])
    assert s == {1: ["V2"], 2: ["II", "V2"], 3: ["I", "II", "V2"], 6: ["I", "II", "V1", "V2", "V4", "V5"]}
    with pytest.raises(ValueError):
        M.xai_subsets(["I", "II"])


def test_write_configs_skips_identical_subsets(tmp_path) -> None:
    grid = tmp_path / "grid"
    grid.mkdir()
    for f in (ROOT / "configs" / "train" / "grid").glob("resnet1d_wang_superdiag_leads_*.yaml"):
        shutil.copy(f, grid / f.name)
    ranking = tmp_path / "lead_ranking.json"
    # top-3 = {I, II, V2} = the clinical k=3 set -> not retrained; top-1 = {I} = clinical k=1 -> not retrained
    ranking.write_text(
        json.dumps(
            {
                "ranking": ["I", "II", "V2", "V5", "V1", "V3", "V4", "V6"],
                "split": "rank_val",
                "partial": False,
                "ig_baseline": "lowpass",
                "run_id": "r",
            }
        )
    )
    res = M.write_configs(ranking, grid)
    assert set(res["identical"]) == {
        "resnet1d_wang_superdiag_leads_xai_k1",
        "resnet1d_wang_superdiag_leads_xai_k2",
        "resnet1d_wang_superdiag_leads_xai_k3",
    }
    assert res["queued"] == ["configs/train/grid/resnet1d_wang_superdiag_leads_xai_k6.yaml 0"]
    cfg = yaml.safe_load((grid / "resnet1d_wang_superdiag_leads_xai_k6.yaml").read_text())
    assert cfg["data"]["leads"] == ["I", "II", "V1", "V2", "V3", "V5"] and cfg["name"].endswith("xai_k6")
    bad = tmp_path / "partial.json"
    bad.write_text(json.dumps({"ranking": [], "split": "rank_val", "partial": True}))
    with pytest.raises(SystemExit):
        M.write_configs(bad, grid)
