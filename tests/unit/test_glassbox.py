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
    # imputation / scaling statistics (D-024 FeaturePrep) come from the train rows only
    prep = m.estimators[0].named_steps["prep"]
    np.testing.assert_allclose(prep.median_[prep.cols_.index("f0")], np.nanmedian(X.loc[tr, "f0"]))
    assert {"C", "val_a_auroc", "path"} <= set(m.chosen[0])
    # poisoning the val_a features (which are only used to choose C) leaves every fitted statistic unchanged
    Xp = X.copy()
    Xp.loc[va, :] = 1e6
    m2 = fit_lr_features(X.loc[tr], y[:200], tr, Xp.loc[va], y[200:])
    for e1, e2 in zip(m.estimators, m2.estimators, strict=True):
        p1, p2 = e1.named_steps["prep"], e2.named_steps["prep"]
        np.testing.assert_array_equal(p1.median_, p2.median_)
        np.testing.assert_array_equal(p1.mean_, p2.mean_)
        np.testing.assert_array_equal(p1.keep_, p2.keep_)
        cols = [c for c in p1.cols_ if c in _impute_like(X.loc[tr]).columns][:6]
        np.testing.assert_allclose(p1.mean_[:6], _impute_like(X.loc[tr])[cols].mean().to_numpy())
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


def test_feature_prep_rules_d024() -> None:
    from ecgxai.glassbox.models import FeaturePrep

    rng = np.random.default_rng(0)
    n = 1000
    a = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "a": a,
            "a_dup": 2 * a + 1e-6 * rng.normal(size=n),  # |r| ~ 1 with a -> dropped, a kept (first in order)
            "b": rng.normal(size=n),
            "mostly_nan": np.where(rng.random(n) < 0.6, np.nan, 1.0),  # > 50 % NaN -> dropped
            "rare_nan": rng.normal(size=n),
            "some_nan": rng.normal(size=n),
            "const": np.ones(n),
        }
    )
    X.loc[:2, "rare_nan"] = np.nan  # 0.3 % -> imputed, no indicator
    X.loc[:99, "some_nan"] = np.nan  # 10 % -> indicator
    X.loc[500, "b"] = 1e6  # outlier -> clipped at +5
    p = FeaturePrep().fit(X)
    assert p.dropped_missing_ == ["mostly_nan"]
    assert p.ind_cols_ == ["some_nan"]
    assert "a_dup" in p.dropped_collinear_ and "a" in p.names_
    assert "const" in p.dropped_constant_ and "const" not in p.names_
    Z = p.transform(X)
    assert Z.shape == (n, len(p.names_)) and np.abs(Z).max() <= 5.0 and not np.isnan(Z).any()
    assert list(p.get_feature_names_out()) == p.names_ and "missingindicator_some_nan" in p.names_
    # fitted on the given rows only: refitting on other rows changes the stored statistics
    q = FeaturePrep().fit(X.iloc[500:])
    assert not np.allclose(p.mean_[: len(q.mean_)], q.mean_[: len(p.mean_)])


def test_lr_features_records_path_and_importance_by_name() -> None:
    from ecgxai.glassbox.regions import feature_region_map, lr_importance

    rng = np.random.default_rng(1)
    n = 400
    r5 = rng.normal(size=n)
    X = pd.DataFrame(
        {"R_Amp_V5": r5, "R_Amp_V5_copy": r5 * 1.0001, "ST_Elev_V2": rng.normal(size=n), "age": rng.normal(60, 10, n)},
        index=np.arange(n) + 1000,
    )
    y = np.stack([(r5 > 0).astype(int), (X["ST_Elev_V2"] > 0).astype(int)], axis=1)
    tr, va = X.index[:300].to_numpy(), X.index[300:].to_numpy()
    m = fit_lr_features(X.loc[tr], y[:300], tr, X.loc[va], y[300:])
    for k in (0, 1):
        assert [p["C"] for p in m.chosen[k]["path"]] == [0.01, 0.1, 1.0]  # small to large, warm-started
        assert all({"n_iter", "converged"} <= set(p) for p in m.chosen[k]["path"])
    assert m.chosen["prep"]["dropped_collinear"] == ["R_Amp_V5_copy"]
    imp = lr_importance(m.estimators[0], m.columns)
    assert imp["R_Amp_V5_copy"] == 0.0 and imp["R_Amp_V5"] > imp["ST_Elev_V2"]
    assert feature_region_map(m.columns)["mapped"].sum() >= 2
    assert m.predict(X.loc[va]).shape == (100, 2)
