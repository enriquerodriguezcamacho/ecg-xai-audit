"""Splits (SPEC §2.4, leakage checklist §2.6). Needs data/processed/meta.parquet."""

import numpy as np
import pytest

from ecgxai.data.cache import load_meta
from ecgxai.data.splits import make_splits

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def meta():
    return load_meta()


def test_splits_patient_disjoint(meta) -> None:
    s = make_splits(meta)
    pat = {k: set(meta.loc[v, "patient_id"]) for k, v in s.items()}
    keys = list(s)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            assert not (pat[a] & pat[b]), (a, b)
            assert not (set(s[a]) & set(s[b])), (a, b)


def test_split_folds_and_drop(meta) -> None:
    s = make_splits(meta)
    folds = {k: set(meta.loc[v, "strat_fold"]) for k, v in s.items()}
    assert folds == {"train": set(range(1, 9)), "val_a": {9}, "val_b": {9}, "test": {10}}
    used = np.concatenate(list(s.values()))
    assert set(used) == set(meta.index[meta["has_superclass"]])
    assert len(meta) - len(used) == int((~meta["has_superclass"]).sum())


def test_val_halves_and_determinism(meta) -> None:
    a, b = make_splits(meta, seed=0), make_splits(meta, seed=0)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    pa = meta.loc[a["val_a"], "patient_id"].nunique()
    pb = meta.loc[a["val_b"], "patient_id"].nunique()
    assert abs(pa - pb) <= 1
    c = make_splits(meta, seed=1)
    assert not np.array_equal(a["val_a"], c["val_a"])
    np.testing.assert_array_equal(a["train"], c["train"])


def test_normalizer_file_fitted_on_train(meta) -> None:
    from ecgxai.data.cache import PROCESSED
    from ecgxai.data.normalization import Normalizer, ids_sha256

    n = Normalizer.load(PROCESSED / "normalizer.json")
    s = make_splits(meta)
    assert n.fitted_on == ids_sha256(s["train"])
    for k in ("val_a", "val_b", "test"):
        assert n.fitted_on != ids_sha256(np.concatenate([s["train"], s[k]]))
