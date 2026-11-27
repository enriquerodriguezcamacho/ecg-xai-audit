"""Comparison rule for the development parameters recomputed on the DGX (exact for discrete, 1e-6 for continuous)."""

from ecgxai.interventions.dev_params import compare


def test_compare_exact_discrete_and_tolerant_continuous() -> None:
    exp = {"thr": [0.5, float("inf")], "n": 10, "op": ">", "sha": "ab", "ok": True}
    assert compare(exp, {"thr": [0.5 + 5e-7, float("inf")], "n": 10, "op": ">", "sha": "ab", "ok": True}) == []
    assert compare(exp, {"thr": [0.5 + 2e-6, float("inf")], "n": 10, "op": ">", "sha": "ab", "ok": True})
    assert compare(exp, {"thr": [0.5, float("inf")], "n": 11, "op": ">", "sha": "ab", "ok": True})
    assert compare(exp, {"thr": [0.5, float("inf")], "n": 10, "op": ">=", "sha": "ab", "ok": True})
    assert compare(exp, {"thr": [0.5, float("inf")], "n": 10, "op": ">", "sha": "ac", "ok": True})
    assert compare(exp, {"thr": [0.5], "n": 10, "op": ">", "sha": "ab", "ok": True})
    assert compare(exp, {"thr": [0.5, 1e9], "n": 10, "op": ">", "sha": "ab", "ok": True})
    assert compare(exp, {"thr": [0.5, float("inf")], "n": 10, "op": ">", "sha": "ab"})
