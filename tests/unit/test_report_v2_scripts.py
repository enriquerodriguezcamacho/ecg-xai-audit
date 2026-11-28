"""Report v2 helpers: the written rule that picks the local case, and the overfitting summary."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from ecgxai.data import REPO_ROOT


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_local_case_rule_takes_the_most_probable_correct_listed_record() -> None:
    C = _load("make_case_maps")
    probe = [[10, "MI"], [11, "MI"], [12, "CD"], [13, "MI"]]
    ids = np.array([10, 11, 12, 13])
    p = np.array([[0.2, 0.7], [0.1, 0.95], [0.0, 0.99], [0.3, 0.4]])  # column 1 = MI
    thr = np.array([0.5, 0.5])
    assert C.select_local_case(probe, ids, p, thr, 1, "MI") == 11  # 12 has a higher p but is not listed for MI
    with pytest.raises(SystemExit):
        C.select_local_case(probe, ids, p, np.array([0.5, 0.99]), 1, "MI")


def test_overfit_summary_aggregates_runs() -> None:
    T = _load("train_auroc")
    train = pd.DataFrame({"run_id": ["a", "b"], "train_macro_auroc": [0.96, 0.98], "val_a_macro_auroc": [0.93, 0.94]})
    s = T.summary(train).set_index(["split", "metric"])
    assert s.loc[("train", "macro_auroc"), "mean"] == pytest.approx(0.97)
    assert s.loc[("val_a", "macro_auroc"), "min"] == pytest.approx(0.93)
    assert s.loc[("train", "macro_auroc"), "n_runs"] == 2
