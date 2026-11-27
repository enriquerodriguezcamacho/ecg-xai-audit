"""EXPLORATORY, not pre-registered (D-050): audit of the already trained EBM (no refit).

uv run python scripts/posthoc_ebm_audit.py

Reads results/glassbox/models/ebm_features.joblib (one EBM per superclass, fitted on folds 1-8). Writes to
results/posthoc/:
- ebm_terms.csv: the 10 most important terms per class (interpret's term_importances: mean |term score| on the
  training data), with their rank;
- ebm_shapes.csv: the shape functions of the terms in ``SHAPES`` (bin edges and score in logit units);
- ebm_local.csv: the term contributions of the local-case record (results/cases/local_case.json, D-049) for every
  class, from its Uni-G features only (no label), with the intercept and the resulting logit.
No metric is computed. Refuses to run unless the unlock flag and results/final exist (the local record is in fold 10).
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta
from ecgxai.glassbox.features import load_features

RES = REPO_ROOT / "results"
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
SHAPES = (("CD", "Rp_Amp_V1"), ("CD", "QRS_Dur_Global"), ("MI", "Q_Dur_aVF"))
TOP = 10


def check_gate(res: Path = RES) -> None:
    if not (res / "FINAL_EVAL_UNLOCKED").is_file() or not (res / "final" / "MANIFEST.json").is_file():
        raise SystemExit("only after the unlock and once results/final exists (D-050)")


def top_terms(names: list[str], importances: np.ndarray, k: int = TOP) -> pd.DataFrame:
    """The ``k`` terms with the largest importance, ranked from 1.

    Parameters
    ----------
    names : (M,) term names; importances : (M,) non-negative importances.
    """
    order = np.argsort(-np.asarray(importances, float), kind="stable")[:k]
    return pd.DataFrame(
        {"rank": np.arange(1, len(order) + 1), "term": [names[i] for i in order], "importance": importances[order]}
    )


def local_contributions(names: list[str], contrib: np.ndarray, values: dict, intercept: float) -> pd.DataFrame:
    """Term contributions of one record sorted by |contribution|, with its feature value (NaN for interactions)."""
    d = pd.DataFrame({"term": names, "contribution": np.asarray(contrib, float)})
    d["value"] = [values.get(n, np.nan) for n in names]
    d = d.reindex(d["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    d["intercept"] = intercept
    d["logit"] = intercept + float(np.sum(contrib))
    return d


def main() -> None:
    check_gate()
    g = joblib.load(RES / "glassbox" / "models" / "ebm_features.joblib")
    out = RES / "posthoc"
    out.mkdir(exist_ok=True)
    terms = []
    for k, c in enumerate(CLASSES):
        e = g.estimators[k]
        terms.append(top_terms(list(e.term_names_), np.asarray(e.term_importances())).assign(**{"class": c}))
    pd.concat(terms)[["class", "rank", "term", "importance"]].to_csv(out / "ebm_terms.csv", index=False)

    shapes = []
    for c, term in SHAPES:
        e = g.estimators[CLASSES.index(c)]
        i = list(e.term_names_).index(term)
        d = e.explain_global().data(i)
        edges, scores = np.asarray(d["names"], float), np.asarray(d["scores"], float)
        shapes.append(
            pd.DataFrame({"class": c, "term": term, "x_low": edges[:-1], "x_high": edges[1:], "score": scores})
        )
    pd.concat(shapes).to_csv(out / "ebm_shapes.csv", index=False)

    case = json.loads((RES / "cases" / "local_case.json").read_text())
    eid = int(case["ecg_id"])
    X = load_features(load_meta(), np.array([eid]))[g.columns]
    rows = []
    for k, c in enumerate(CLASSES):
        e = g.estimators[k]
        contrib = e.eval_terms(X)[0]
        vals = {col: float(X.iloc[0][col]) for col in X.columns}
        rows.append(local_contributions(list(e.term_names_), contrib, vals, float(e.intercept_[0])).assign(
            ecg_id=eid, **{"class": c}
        ))  # fmt: skip
    loc = pd.concat(rows)
    loc.to_csv(out / "ebm_local.csv", index=False)
    print(pd.concat(terms).groupby("class").head(5).to_string(index=False))
    mi = loc[loc["class"] == "MI"]
    print(mi.head(8).round(3).to_string(index=False))
    print("[posthoc_ebm_audit] -> results/posthoc/ebm_terms.csv, ebm_shapes.csv, ebm_local.csv (exploratory, D-050)")


if __name__ == "__main__":
    main()
