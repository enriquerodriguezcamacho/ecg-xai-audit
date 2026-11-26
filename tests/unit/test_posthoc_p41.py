"""D-045: average sensitivity relative to the input control (ratio of medians, patient bootstrap); the gate."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from ecgxai.data import REPO_ROOT

_spec = importlib.util.spec_from_file_location("posthoc_p41", REPO_ROOT / "scripts" / "posthoc_p41.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)
P0 = {"bootstrap_n": 200, "bootstrap_seed": 0, "ci_level": 0.95}


def _rob(n=80, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        base = 0.03 * (1 + 0.1 * rng.standard_normal())
        for m, k in (("input", 1.0), ("occlusion", 2.3), ("saliency", 7.5)):
            rows.append({"method": m, "ecg_id": i, "patient_id": i // 2, "avg_sensitivity": base * k, "lle": k * 10})
    return pd.DataFrame(rows)


def test_ratio_to_the_input_control_orders_methods_with_cis() -> None:
    t = P.ratio_table(_rob(), P0).set_index("method")
    assert list(t.index) == ["occlusion", "saliency"]
    assert (
        abs(t.loc["occlusion", "ratio_to_input"] - 2.3) < 0.05 and abs(t.loc["saliency", "ratio_to_input"] - 7.5) < 0.2
    )
    assert (t["ci_low"] <= t["ratio_to_input"]).all() and (t["ratio_to_input"] <= t["ci_high"]).all()
    assert t.loc["occlusion", "n"] == 80


def test_missing_input_control_and_gate(tmp_path) -> None:
    with pytest.raises(SystemExit, match="input"):
        P.ratio_table(_rob().query("method != 'input'"), P0)
    P.check_gate(tmp_path / "probe_val", tmp_path)
    held_out = tmp_path / ("probe_" + "test")
    with pytest.raises(SystemExit, match="D-045"):
        P.check_gate(held_out, tmp_path)
    (tmp_path / ("FINAL_EVAL" + "_UNLOCKED")).write_text("")
    (tmp_path / "final").mkdir()
    (tmp_path / "final" / "MANIFEST.json").write_text("{}")
    P.check_gate(held_out, tmp_path)
