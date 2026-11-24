"""D-035 CPU-vs-GPU comparison helpers on synthetic stores and summaries."""

import numpy as np
import pandas as pd
import pytest

from ecgxai.xai_eval.repro import attribution_diff, flag_diff, metric_diff


def _entry(a, steps=None):
    e = {"ids": np.arange(len(a)), "targets": np.zeros(len(a), int), "group_time": a}
    if steps is not None:
        e["extra_n_steps"] = np.asarray(steps)
    return e


def test_attribution_tolerances_and_retry_exclusion() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(100, 7, 50))
    d = attribution_diff(_entry(a), _entry(a + 1e-5 * np.abs(a).max()), "saliency")
    assert d["reproducible"] and d["tolerance"] == 1e-3
    d = attribution_diff(_entry(a), _entry(a * 1.005), "ig_zero")  # 0.5 % relative: fine for IG, not for saliency
    assert d["reproducible"] and not attribution_diff(_entry(a), _entry(a * 1.005), "occlusion")["reproducible"]
    b = a.copy()
    b[-3:] *= 2  # three samples retried with 128 steps on one device only -> excluded and counted
    d = attribution_diff(_entry(a, [64] * 100), _entry(b, [64] * 97 + [128] * 3), "ig_lowpass")
    assert d["n_retry_decision_differs"] == 3 and d["reproducible"]
    with pytest.raises(ValueError):
        attribution_diff(_entry(a), {**_entry(a), "ids": np.arange(1, 101)}, "saliency")


def test_metric_and_flag_diff() -> None:
    c = pd.DataFrame(
        {
            "check": ["complexity", "mprt"],
            "method": ["ig_zero"] * 2,
            "metric": ["gini", "spearman_abs"],
            "median": [0.50, 0.3],
        }
    )
    g = pd.DataFrame(
        {
            "check": ["complexity", "mprt"],
            "method": ["ig_zero"] * 2,
            "metric": ["gini", "spearman_abs"],
            "median": [0.515, 0.9],
        }
    )
    m = metric_diff(c, g)
    assert len(m) == 1 and not m["within_tolerance"].iloc[0]  # mprt is not a store-only check: not compared
    assert flag_diff({"ig_zero": {"P3.6": "pass"}}, {"ig_zero": {"P3.6": "fail"}}) == [
        "ig_zero P3.6: cpu pass vs gpu fail"
    ]
