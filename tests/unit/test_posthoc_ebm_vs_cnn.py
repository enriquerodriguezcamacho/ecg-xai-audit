"""D-046: paired EBM - CNN macro AUROC on a fake fold; the gate."""

import importlib.util

import numpy as np
import pytest

from ecgxai.data import REPO_ROOT

_spec = importlib.util.spec_from_file_location("posthoc_ebm", REPO_ROOT / "scripts" / "posthoc_ebm_vs_cnn.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)


def test_paired_difference_has_the_right_sign_and_a_ci() -> None:
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random((n, 3)) < 0.3).astype(int)
    pts = np.arange(n) // 2
    good = np.clip(y * 0.6 + rng.random(y.shape) * 0.5, 0, 1)
    worse = [np.clip(y * 0.3 + rng.random(y.shape) * 0.7, 0, 1) for _ in range(3)]
    t = P.compare(y, good, worse, pts, n=200, seed=0).set_index("comparison")
    for row in t.itertuples():
        assert row.diff > 0 and row.ci_low <= row.diff <= row.ci_high and row.ci_low > 0
    assert t["n_patients"].iloc[0] == n // 2


def test_gate(tmp_path) -> None:
    with pytest.raises(SystemExit, match="D-046"):
        P.check_gate(tmp_path)
