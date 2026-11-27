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


def test_classify_shas_accepts_docs_only_and_queue_branch() -> None:
    from ecgxai.xai_eval.repro import classify_shas

    diffs = {"a0f1bdd": "", "01461dd": " scripts/run_reliance.py | 10 +", "deadbee": None, "c0ffee0": " src/x.py | 1 +"}
    shas = {
        "09a2650": ["runs/r4b/run.json"],
        "a0f1bdd": ["xai_eval/R1/probe_val/verdicts.json"],
        "01461dd": ["reliance/summary.json", "global/R1/status.json"],
    }
    rep = classify_shas(shas, "09a2650", lambda r, s: diffs[s], queue_prefixes=("reliance/", "global/"))
    st = {r["sha"]: r["status"] for r in rep["shas"]}
    assert rep["ok"] and st == {"09a2650": "reference", "a0f1bdd": "same code", "01461dd": "queue branch"}
    bad = classify_shas({"c0ffee0": ["xai/R1/saliency/probe_val.npz"]}, "09a2650", lambda r, s: diffs[s], ("global/",))
    assert not bad["ok"] and bad["shas"][0]["status"] == "code differs"
    unk = classify_shas({"deadbee": ["xai_eval/v.json"]}, "09a2650", lambda r, s: diffs[s])
    assert not unk["ok"] and unk["shas"][0]["status"] == "unknown sha"


def test_failure_detail_flags_near_zero_differences() -> None:
    from ecgxai.xai_eval.repro import failure_detail

    rng = np.random.default_rng(0)
    a = rng.random((5, 7, 100))
    a[:, :, 50:] *= 1e-4  # half the elements are near zero
    b = a.copy()
    b[:, :, 50:] += 5e-3  # differences only on the near-zero half
    r = failure_detail(a, b)
    assert r["median_share_near_zero_among_differing"] == 1.0
    assert abs(r["median_share_near_zero_overall"] - 0.5) < 0.01
    assert r["median_top_overlap"] == 1.0 and r["median_spearman"] > 0.9
    same = failure_detail(a, a)
    assert same["median_max_abs_diff"] == 0 and np.isnan(same["median_share_near_zero_among_differing"])
