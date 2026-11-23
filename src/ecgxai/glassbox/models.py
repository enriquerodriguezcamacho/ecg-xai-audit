"""Glass-box baselines (SPEC §7): prevalence, LR (age + sex), elastic-net LR on features, EBM. Every fitting function
takes the train ids explicitly and records them (``fitted_on``); hyperparameters are chosen on val_a only.
"""

import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ecgxai.data.normalization import ids_sha256
from ecgxai.eval.metrics import per_class_auroc

LR_FEATURE_CS = (0.01, 0.1, 1.0)
LR_TOL = 1e-3  # D-024 (sklearn default 1e-4)
AGE_SEX = ["age", "sex_female"]


@dataclass
class GlassBox:
    """Per-class fitted estimators plus provenance.

    Attributes
    ----------
    name : str
    estimators : list
        One fitted estimator per class (``predict_proba``), or None for the prevalence baseline.
    columns : list[str]
        Feature columns used.
    fitted_on : str
        ``ids_sha256`` of the train ids.
    prevalence : np.ndarray
        (C,) train prevalence.
    chosen : dict
        Hyperparameters chosen on val_a (per class).
    """

    name: str
    estimators: list | None
    columns: list[str]
    fitted_on: str
    prevalence: np.ndarray
    chosen: dict = field(default_factory=dict)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """(N, C) scores."""
        if self.estimators is None:
            return np.tile(self.prevalence, (len(X), 1))
        return np.stack([e.predict_proba(X[self.columns])[:, 1] for e in self.estimators], axis=1)


def fit_prevalence(y_train: np.ndarray, train_ids: np.ndarray) -> GlassBox:
    return GlassBox("prevalence", None, [], ids_sha256(train_ids), y_train.mean(axis=0))


def fit_lr_agesex(X_train: pd.DataFrame, y_train: np.ndarray, train_ids: np.ndarray) -> GlassBox:
    """One-vs-rest LogisticRegression(C=1.0) on age and sex (median imputation, fitted on train)."""
    _check(X_train, train_ids)
    est = []
    for k in range(y_train.shape[1]):
        p = Pipeline([("imp", SimpleImputer(strategy="median")), ("lr", LogisticRegression(C=1.0, max_iter=1000))])
        est.append(p.fit(X_train[AGE_SEX], y_train[:, k]))
    return GlassBox("lr_age_sex", est, AGE_SEX, ids_sha256(train_ids), y_train.mean(axis=0))


class FeaturePrep(BaseEstimator, TransformerMixin):
    """Label-free preprocessing of the LR-features baseline, fitted on train only (D-024).

    1. drop columns with more than ``max_missing`` NaN; 2. missing indicators only for columns with at least
    ``min_missing_indicator`` NaN; 3. median imputation; 4. standardisation; 5. clip z to +/- ``clip_z``;
    6. collinearity filter: walking the columns in order, drop a column whose |Pearson r| with an already kept column
    exceeds ``max_abs_r`` (computed on the train rows). Indicators are appended after the features, standardised and
    clipped the same way. ``get_feature_names_out`` gives the kept names ("missingindicator_<f>" for indicators).
    """

    def __init__(
        self,
        max_missing: float = 0.5,
        min_missing_indicator: float = 0.01,
        clip_z: float = 5.0,
        max_abs_r: float = 0.95,
    ) -> None:
        self.max_missing, self.min_missing_indicator = max_missing, min_missing_indicator
        self.clip_z, self.max_abs_r = clip_z, max_abs_r

    def _raw(self, X: pd.DataFrame) -> np.ndarray:
        Z = X[self.cols_].to_numpy(float)
        Z = np.where(np.isnan(Z), self.median_, Z)
        ind = X[self.ind_cols_].isna().to_numpy(float)
        return np.hstack([Z, ind])

    def fit(self, X: pd.DataFrame, y=None) -> "FeaturePrep":
        miss = X.isna().mean()
        self.dropped_missing_ = sorted(miss.index[miss > self.max_missing])
        self.cols_ = [c for c in X.columns if miss[c] <= self.max_missing]
        self.ind_cols_ = [c for c in self.cols_ if miss[c] >= self.min_missing_indicator]
        self.median_ = np.nanmedian(X[self.cols_].to_numpy(float), axis=0)
        R = self._raw(X)
        self.mean_, sd = R.mean(0), R.std(0)
        self.scale_ = np.where(sd > 0, sd, 1.0)
        Zs = np.clip((R - self.mean_) / self.scale_, -self.clip_z, self.clip_z)
        names = self.cols_ + [f"missingindicator_{c}" for c in self.ind_cols_]
        const = sd == 0
        corr = np.corrcoef(Zs[:, ~const], rowvar=False) if (~const).sum() > 1 else np.ones((1, 1))
        idx = np.flatnonzero(~const)
        keep_pos: list[int] = []  # positions in idx (rows/cols of corr) of the kept columns
        for j in range(len(idx)):
            if not keep_pos or np.abs(corr[j, keep_pos]).max() <= self.max_abs_r:
                keep_pos.append(j)
        keep = idx[keep_pos].tolist()
        self.keep_ = np.array(sorted(keep), dtype=int)
        self.names_ = [names[k] for k in self.keep_]
        self.dropped_constant_ = [names[k] for k in np.flatnonzero(const)]
        self.dropped_collinear_ = [names[k] for k in idx if k not in set(keep)]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Zs = np.clip((self._raw(X) - self.mean_) / self.scale_, -self.clip_z, self.clip_z)
        return Zs[:, self.keep_]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(self.names_, dtype=object)


def fit_lr_features(
    X_train: pd.DataFrame, y_train: np.ndarray, train_ids: np.ndarray, X_val_a: pd.DataFrame, y_val_a: np.ndarray
) -> GlassBox:
    """Elastic-net LR per class on all features (SPEC §7, saga, l1_ratio 0.5, C in ``LR_FEATURE_CS``, max_iter 5000)
    with the D-024 preprocessing (``FeaturePrep``, fitted once on train) and tol 1e-3; C is walked from small to large
    with warm starts and chosen per class by val_a AUROC. ``chosen`` records C, val_a AUROC, n_iter and convergence
    for every C, and the preprocessing drops."""
    _check(X_train, train_ids)
    cols = list(X_train.columns)
    prep = FeaturePrep().fit(X_train[cols])
    Z_tr, Z_va = prep.transform(X_train[cols]), prep.transform(X_val_a[cols])
    est, chosen = [], {}
    for k in range(y_train.shape[1]):
        lr = LogisticRegression(
            solver="saga", l1_ratio=0.5, C=LR_FEATURE_CS[0], max_iter=5000, tol=LR_TOL, warm_start=True, random_state=0
        )
        best, path = None, []
        for c in sorted(LR_FEATURE_CS):
            lr.set_params(C=c)
            lr.fit(Z_tr, y_train[:, k])
            auc = per_class_auroc(y_val_a[:, [k]], lr.predict_proba(Z_va)[:, [1]])[0]
            if not np.isfinite(auc):
                raise ValueError(f"val_a AUROC undefined for class {k} (no positives or negatives)")
            n_iter = int(lr.n_iter_[0])
            path.append({"C": c, "val_a_auroc": float(auc), "n_iter": n_iter, "converged": n_iter < lr.max_iter})
            if best is None or auc > best[0]:
                best = (auc, c, copy.deepcopy(lr))
        est.append(Pipeline([("prep", prep), ("lr", best[2])]))
        chosen[k] = {"C": best[1], "val_a_auroc": float(best[0]), "path": path}
    chosen["prep"] = {
        "n_features_in": len(cols),
        "n_features_used": len(prep.names_),
        "dropped_missing": prep.dropped_missing_,
        "dropped_constant": prep.dropped_constant_,
        "dropped_collinear": prep.dropped_collinear_,
        "n_indicators": len(prep.ind_cols_),
    }
    return GlassBox("lr_features", est, cols, ids_sha256(train_ids), y_train.mean(axis=0), chosen)


def fit_ebm(X_train: pd.DataFrame, y_train: np.ndarray, train_ids: np.ndarray, seed: int, n_jobs: int) -> GlassBox:
    """ExplainableBoostingClassifier(interactions=10, random_state=seed) per class (no val_a tuning: SPEC defaults);
    ``n_jobs`` only limits CPU use (the training queue shares the machine)."""
    from interpret.glassbox import ExplainableBoostingClassifier

    _check(X_train, train_ids)
    cols = list(X_train.columns)
    est = [
        ExplainableBoostingClassifier(interactions=10, random_state=seed, n_jobs=n_jobs).fit(
            X_train[cols], y_train[:, k]
        )
        for k in range(y_train.shape[1])
    ]
    return GlassBox("ebm_features", est, cols, ids_sha256(train_ids), y_train.mean(axis=0))


def _check(X: pd.DataFrame, ids: np.ndarray) -> None:
    if len(X) != len(ids) or not np.array_equal(X.index.to_numpy(), np.asarray(ids)):
        raise ValueError("X_train rows must be exactly the train ids, in order")
