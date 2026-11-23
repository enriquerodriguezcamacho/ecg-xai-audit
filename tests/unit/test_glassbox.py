"""Glass-box baselines fit on train only (SPEC §2.6 test_glassbox_fit_train_only, §7)."""

import numpy as np
import pandas as pd
import pytest

from ecgxai.data.normalization import ids_sha256
from ecgxai.glassbox.models import fit_lr_agesex, fit_lr_features, fit_prevalence


def _toy(seed: int = 0, n: int = 300):
    rng = np.random.default_rng(seed)
    ids = np.arange(5000, 5000 + n)
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)], index=pd.Index(ids, name="ecg_id"))
    X["age"] = rng.uniform(20, 90, n)
    X["sex_female"] = rng.integers(0, 2, n).astype(float)
    X.iloc[::7, 0] = np.nan
    y = np.stack([(X["f1"] + rng.normal(0, 0.5, n) > 0), (X["age"] > 60)], axis=1).astype(int)
    return ids, X, y


def test_glassbox_fit_train_only() -> None:
    ids, X, y = _toy()
    tr, va = ids[:200], ids[200:]
    m = fit_lr_features(X.loc[tr], y[:200], tr, X.loc[va], y[200:])
    assert m.fitted_on == ids_sha256(tr) != ids_sha256(ids)
    # imputer statistics come from the train rows only
    imp = m.estimators[0].named_steps["imp"]
    np.testing.assert_allclose(imp.statistics_[0], np.nanmedian(X.loc[tr, "f0"]))
    assert set(m.chosen[0]) == {"C", "val_a_auroc"}
    # poisoning the val_a features (which are only used to choose C) leaves every fitted statistic unchanged
    Xp = X.copy()
    Xp.loc[va, :] = 1e6
    m2 = fit_lr_features(X.loc[tr], y[:200], tr, Xp.loc[va], y[200:])
    for e1, e2 in zip(m.estimators, m2.estimators, strict=True):
        np.testing.assert_array_equal(e1.named_steps["imp"].statistics_, e2.named_steps["imp"].statistics_)
        np.testing.assert_array_equal(e1.named_steps["sc"].mean_, e2.named_steps["sc"].mean_)
        np.testing.assert_array_equal(e1.named_steps["sc"].mean_[:6], np.nanmean(_impute_like(X.loc[tr]), axis=0)[:6])
    with pytest.raises(ValueError):
        fit_lr_features(X.loc[ids], y, tr, X.loc[va], y[200:])  # rows are not exactly the train ids


def _impute_like(X):
    return X.fillna(X.median())


def test_lr_agesex_and_ebm_see_train_ids_only() -> None:
    from ecgxai.glassbox.models import fit_ebm

    ids, X, y = _toy(2)
    tr = ids[:200]
    Xn = X.copy()
    Xn.loc[ids[::5], "age"] = np.nan
    a = fit_lr_agesex(Xn.loc[tr], y[:200], tr)
    np.testing.assert_allclose(a.estimators[0].named_steps["imp"].statistics_[0], np.nanmedian(Xn.loc[tr, "age"]))
    with pytest.raises(ValueError, match="train ids"):
        fit_ebm(X.loc[ids], y, tr, seed=0, n_jobs=1)
    with pytest.raises(ValueError, match="train ids"):
        fit_lr_agesex(X.loc[ids], y, tr)


def test_simple_baselines() -> None:
    ids, X, y = _toy(1)
    tr = ids[:200]
    p = fit_prevalence(y[:200], tr)
    np.testing.assert_allclose(p.predict(X.loc[ids[200:]])[0], y[:200].mean(axis=0))
    a = fit_lr_agesex(X.loc[tr], y[:200], tr)
    assert a.predict(X.loc[ids[200:]]).shape == (100, 2) and a.fitted_on == ids_sha256(tr)
