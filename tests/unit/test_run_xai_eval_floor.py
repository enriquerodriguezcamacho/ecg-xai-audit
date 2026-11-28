"""run_xai_eval.nanmean_quiet: same values as np.nanmean, no warning for an all-NaN column."""

import importlib.util
import warnings

import numpy as np

from ecgxai.data import REPO_ROOT

_spec = importlib.util.spec_from_file_location("run_xai_eval", REPO_ROOT / "scripts" / "run_xai_eval.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)


def test_nanmean_quiet_matches_nanmean_and_is_silent() -> None:
    a = np.array([[1.0, np.nan, 2.0], [3.0, np.nan, np.nan]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = M.nanmean_quiet(a)
    assert np.allclose(out[[0, 2]], [2.0, 2.0]) and np.isnan(out[1])
