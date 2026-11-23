"""Glass-box baselines (SPEC §7): prevalence, LR (age + sex), elastic-net LR on features, EBM. Every fitting function
takes the train ids explicitly and records them (``fitted_on``); hyperparameters are chosen on val_a only.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ecgxai.data.normalization import ids_sha256
from ecgxai.eval.metrics import per_class_auroc

LR_FEATURE_CS = (0.01, 0.1, 1.0)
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


def _lr_features(c: float) -> Pipeline:
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
            (
                "lr",
                LogisticRegression(solver="saga", l1_ratio=0.5, C=c, max_iter=5000, random_state=0),
            ),
        ]
    )


def fit_lr_features(
    X_train: pd.DataFrame, y_train: np.ndarray, train_ids: np.ndarray, X_val_a: pd.DataFrame, y_val_a: np.ndarray
) -> GlassBox:
    """Elastic-net LR per class on all features (l1_ratio=0.5 = SPEC penalty="elasticnet"; sklearn >= 1.8 infers the
    penalty from l1_ratio); C in ``LR_FEATURE_CS`` chosen per class by val_a AUROC."""
    _check(X_train, train_ids)
    cols = list(X_train.columns)
    est, chosen = [], {}
    for k in range(y_train.shape[1]):
        best = None
        for c in LR_FEATURE_CS:
            m = _lr_features(c).fit(X_train[cols], y_train[:, k])
            auc = per_class_auroc(y_val_a[:, [k]], m.predict_proba(X_val_a[cols])[:, [1]])[0]
            if not np.isfinite(auc):
                raise ValueError(f"val_a AUROC undefined for class {k} (no positives or negatives)")
            if best is None or auc > best[0]:
                best = (auc, c, m)
        est.append(best[2])
        chosen[k] = {"C": best[1], "val_a_auroc": float(best[0])}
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
