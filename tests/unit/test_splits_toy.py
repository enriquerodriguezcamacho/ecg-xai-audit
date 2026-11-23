"""make_splits on a toy table (runs in `make test` without data): patient-disjoint, folds, drop, seed."""

import numpy as np
import pandas as pd

from ecgxai.data.splits import make_splits


def _toy(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 600
    patient = rng.integers(0, 200, n)
    fold = (patient % 10) + 1  # PTB-XL assigns all records of a patient to one fold
    return pd.DataFrame(
        {"patient_id": patient, "strat_fold": fold, "has_superclass": rng.random(n) > 0.05},
        index=pd.Index(np.arange(1000, 1000 + n), name="ecg_id"),
    )


def test_splits_patient_disjoint_toy() -> None:
    meta = _toy()
    s = make_splits(meta)
    pats = {k: set(meta.loc[v, "patient_id"]) for k, v in s.items()}
    assert not (pats["val_a"] & pats["val_b"])
    assert all(not (pats[a] & pats[b]) for a in pats for b in pats if a < b)
    assert set(meta.loc[s["test"], "strat_fold"]) == {10}
    assert set(np.concatenate(list(s.values()))) == set(meta.index[meta["has_superclass"]])
    assert abs(len(pats["val_a"]) - len(pats["val_b"])) <= 1
    np.testing.assert_array_equal(make_splits(meta, 0)["val_a"], s["val_a"])
