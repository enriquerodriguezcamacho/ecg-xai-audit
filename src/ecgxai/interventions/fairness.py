"""Fairness audit and post-processing mitigation (SPEC §11.2, PREREGISTRATION P8.3; D-041).

- ``long_table``: per class x group (sex; age bins <40, 40-59, 60-79, >=80) AUROC, TPR and FPR at given thresholds
  (chosen on val_a) and n, the SPEC §11.2 long table.
- ``fit_threshold_optimizers``: one fairlearn ``ThresholdOptimizer`` per class (constraints
  "true_positive_rate_parity", prefit, predict_method "predict_proba", default objective), fitted on val_a ONLY with sex
  as the sensitive feature; ``apply_threshold_optimizers`` applies the fitted objects unchanged (development: val_a,
  in-sample; frozen evaluation: fold 10). Post-processing cannot change AUROC; it changes TPR / FPR only.
"""

import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.base import BaseEstimator, ClassifierMixin

from ecgxai.eval.metrics import check_val_a, per_class_auroc

AGE_BINS = ((0, 40, "<40"), (40, 60, "40-59"), (60, 80, "60-79"), (80, 200, ">=80"))


class ScoreAsProba(ClassifierMixin, BaseEstimator):
    """Prefit wrapper: X is the (N, 1) score column; predict_proba returns [1 - p, p]."""

    def fit(self, X, y):  # never called (prefit=True); present for the sklearn API
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = np.asarray(X, float)[:, 0]
        return np.stack([1 - p, p], axis=1)

    def predict(self, X):
        return (np.asarray(X, float)[:, 0] >= 0.5).astype(int)


def groups(meta: pd.DataFrame, ids: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """{"sex": {"female": mask, "male": mask}, "age": {"<40": mask, ...}} for the records ``ids``."""
    sex = meta.loc[ids, "sex_label"].to_numpy()
    age = meta.loc[ids, "age_clipped"].to_numpy(float)
    return {
        "sex": {g: sex == g for g in ("female", "male")},
        "age": {name: (age >= lo) & (age < hi) for lo, hi, name in AGE_BINS},
    }


def _rates(y: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos, neg = y == 1, y == 0
    with np.errstate(invalid="ignore", divide="ignore"):
        return (pred & pos).sum(0) / pos.sum(0), (pred & neg).sum(0) / neg.sum(0)


def long_table(
    model: str, mitigation: str, y: np.ndarray, p: np.ndarray, pred: np.ndarray, grp: dict, classes: list[str]
) -> pd.DataFrame:
    """SPEC §11.2 long table: model, mitigation, attribute, group, class, auroc, tpr, fpr, n.

    ``pred`` (N, C) bool are the decisions (val_a thresholds, or a ThresholdOptimizer's output)."""
    rows = []
    for attr, gs in grp.items():
        for g, mask in gs.items():
            if mask.sum() == 0:
                continue
            auc = per_class_auroc(y[mask], p[mask])
            tpr, fpr = _rates(y[mask], pred[mask])
            for k, c in enumerate(classes):
                rows.append(
                    {
                        "model": model,
                        "mitigation": mitigation,
                        "attribute": attr,
                        "group": g,
                        "class": c,
                        "auroc": float(auc[k]),
                        "tpr": float(tpr[k]),
                        "fpr": float(fpr[k]),
                        "n": int(mask.sum()),
                        "n_pos": int(y[mask, k].sum()),
                    }
                )
    return pd.DataFrame(rows)


def max_tpr_gap(y: np.ndarray, pred: np.ndarray, female: np.ndarray, male: np.ndarray) -> float:
    tf, _ = _rates(y[female], pred[female])
    tm, _ = _rates(y[male], pred[male])
    return float(np.nanmax(np.abs(tf - tm)))


def fit_threshold_optimizers(
    y_val_a: np.ndarray, p_val_a: np.ndarray, sex_val_a: np.ndarray, *, ids: np.ndarray, allowed=None
) -> list[ThresholdOptimizer]:
    """One TPR-parity ThresholdOptimizer per class, fitted on val_a only (``ids`` checked to be val_a)."""
    check_val_a(ids, allowed)
    out = []
    for k in range(y_val_a.shape[1]):
        to = ThresholdOptimizer(
            estimator=ScoreAsProba().fit(None, None),
            constraints="true_positive_rate_parity",
            prefit=True,
            predict_method="predict_proba",
        )
        to.fit(p_val_a[:, [k]], y_val_a[:, k], sensitive_features=sex_val_a)
        out.append(to)
    return out


def apply_threshold_optimizers(tos: list[ThresholdOptimizer], p: np.ndarray, sex: np.ndarray, seed: int = 0):
    """(N, C) bool decisions of the fitted optimizers (randomised thresholds drawn with ``seed``)."""
    return np.stack(
        [
            np.asarray(to.predict(p[:, [k]], sensitive_features=sex, random_state=seed)).astype(bool)
            for k, to in enumerate(tos)
        ],
        axis=1,
    )


__all__ = [
    "groups",
    "long_table",
    "max_tpr_gap",
    "fit_threshold_optimizers",
    "apply_threshold_optimizers",
    "ScoreAsProba",
]
