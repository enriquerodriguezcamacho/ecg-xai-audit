"""SPEC §11.2 fairness helpers on synthetic data: long table, val_a-only ThresholdOptimizer, TPR-gap reduction."""

import numpy as np
import pandas as pd
import pytest

from ecgxai.interventions.fairness import (
    apply_threshold_optimizers,
    fit_threshold_optimizers,
    groups,
    long_table,
    max_tpr_gap,
)


def _toy(n=1200, c=2, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.arange(5000, 5000 + n)
    sex = np.where(rng.random(n) < 0.5, "female", "male")
    y = (rng.random((n, c)) < 0.35).astype(int)
    shift = np.where(sex == "female", -0.25, 0.0)[:, None]  # scores systematically lower for women
    p = np.clip(0.55 * y + 0.35 * rng.random((n, c)) + shift + 0.1, 0, 1)
    meta = pd.DataFrame({"sex_label": sex, "age_clipped": rng.integers(20, 95, n).astype(float)}, index=ids)
    return ids, y, p, sex, meta


def test_long_table_has_every_group_and_class() -> None:
    ids, y, p, _, meta = _toy()
    g = groups(meta, ids)
    df = long_table("m", "none", y, p, p >= 0.5, g, ["A", "B"])
    assert set(df.columns) >= {"model", "mitigation", "attribute", "group", "class", "auroc", "tpr", "fpr", "n"}
    assert set(df["group"]) == {"female", "male", "<40", "40-59", "60-79", ">=80"} and len(df) == 6 * 2
    assert df.groupby(["attribute", "class"])["n"].sum().eq(len(ids)).all()


def test_threshold_optimizer_fits_on_val_a_only_and_reduces_the_tpr_gap() -> None:
    ids, y, p, sex, _ = _toy()
    with pytest.raises(ValueError):
        fit_threshold_optimizers(y, p, sex, ids=ids, allowed=np.arange(10))
    tos = fit_threshold_optimizers(y, p, sex, ids=ids, allowed=ids)
    f, m = sex == "female", sex == "male"
    before = max_tpr_gap(y, p >= 0.5, f, m)
    # applied unchanged to a held-out set drawn from the same process
    ids2, y2, p2, sex2, _ = _toy(seed=1)
    after = max_tpr_gap(y2, apply_threshold_optimizers(tos, p2, sex2, seed=0), sex2 == "female", sex2 == "male")
    assert before > 0.2 and after < before / 2
    a = apply_threshold_optimizers(tos, p2, sex2, seed=0)
    assert np.array_equal(a, apply_threshold_optimizers(tos, p2, sex2, seed=0))  # deterministic given the seed
