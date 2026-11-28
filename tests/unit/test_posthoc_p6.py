"""D-044 post-hoc localisation against a random map: the ratio removes the limb-group bias; the gate; a fake fold."""

import importlib.util

import numpy as np
import pandas as pd
import pytest
import torch

from ecgxai.data import REPO_ROOT

_spec = importlib.util.spec_from_file_location("posthoc_p6", REPO_ROOT / "scripts" / "posthoc_p6.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)
T = 100


def _limb_mask(n):
    m = torch.zeros(n, 7, T, dtype=torch.bool)
    m[:, 0, 20:40] = True  # limb group x a window
    return m


def test_random_map_has_ratio_about_one_although_its_coverage_ratio_is_biased() -> None:
    ids = np.arange(5000, 5040)
    mask = _limb_mask(len(ids))
    rnd = P.random_groups(ids, (12, T), "contribution", seed=123)  # an independent random map, same grouping
    from ecgxai.xai_eval.localization import coverage_ratio

    assert np.nanmedian(coverage_ratio(rnd, mask, "contribution")) > 1.5  # the P6 bias on limb masks
    r = P.ratios(rnd, "contribution", ids, mask, n_random=10)
    assert 0.6 < np.nanmedian(r) < 1.6


def test_a_map_concentrated_in_the_mask_is_well_above_random() -> None:
    ids = np.arange(7000, 7030)
    mask = _limb_mask(len(ids))
    a = torch.zeros(len(ids), 7, T)
    a[:, 0, 20:40] = 1.0
    for kind in ("contribution", "sensitivity", "temporal"):
        assert np.nanmedian(P.ratios(a, kind, ids, mask, n_random=5)) > 3, kind


def test_summary_on_a_fake_fold_and_ci() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "method": "ig",
            "class": "IMI",
            "ecg_id": np.arange(60),
            "patient_id": np.arange(60) // 2,
            "coverage_ratio": rng.random(60) + 2,
            "ratio_to_random": rng.random(60) + 1.5,
        }
    )
    s = P.summarise(df, {"bootstrap_n": 200, "bootstrap_seed": 0, "ci_level": 0.95})
    row = s.iloc[0]
    assert row["n"] == 60 and row["ci_low"] <= row["median_ratio_to_random"] <= row["ci_high"] and row["above_random"]


def test_gate_refuses_the_held_out_split_before_unlock_and_final(tmp_path) -> None:
    P.check_gate("probe_val", tmp_path)  # development: always allowed
    other = "probe_" + "test"
    with pytest.raises(SystemExit, match="D-044"):
        P.check_gate(other, tmp_path)
    (tmp_path / ("FINAL_EVAL" + "_UNLOCKED")).write_text("")
    with pytest.raises(SystemExit, match="D-044"):
        P.check_gate(other, tmp_path)  # unlocked, but no results/final yet
    (tmp_path / "final").mkdir()
    (tmp_path / "final" / "MANIFEST.json").write_text("{}")
    P.check_gate(other, tmp_path)
