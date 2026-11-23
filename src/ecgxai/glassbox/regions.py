"""Map glass-box features to (lead group, wave) cells and aggregate their importance (SPEC §7, M8).

Uni-G names are <wave token>_<measure>_<lead | Global>. Lead: I, II, III, aVR, aVL, aVF -> limb; V1-V6 -> itself;
Global and vectorcardiographic (VM_*) features -> all 7 groups (importance split equally). Wave token: P* -> P;
PR_Amp, PR_Int -> PR; Q, R, S (and primes), QRS*, Delta -> QRS; ST* -> ST; T* (incl. T prime "Tp") -> T. Frontal axes
use the limb leads. Multi-wave or rhythm features (QT, RR, HR, QRS-T angle, LVH strain) and age / sex are unmapped and
listed, never dropped silently.
"""

import re

import numpy as np
import pandas as pd

from ecgxai.data.segments import WAVES
from ecgxai.leads import GROUPS, LIMB

ALL = "all"
_LEAD = re.compile(r"_(I|II|III|aVR|aVL|aVF|V[1-6]|Global)$")
_UNMAPPED_PREFIX = ("QT_", "RR_", "HR_", "VM_Ang_QRS-T", "LVH_")


def _wave(name: str) -> str | None:
    if name.startswith(_UNMAPPED_PREFIX):
        return None
    if name.startswith("VM_"):
        return "QRS" if name.endswith("QRS") else "T" if name.endswith("T") else None
    tok = name.split("_", 1)[0]
    if tok in ("PR",):
        return "PR"
    if tok.startswith("ST"):
        return "ST"
    if tok.startswith("QRS") or tok in ("Q", "R", "Rp", "Rpp", "S", "Sp", "Spp", "Delta"):
        return "QRS"
    if tok.startswith("P"):
        return "P"
    if tok.startswith("T"):
        return "T"
    return None


def feature_region_map(features: list[str]) -> pd.DataFrame:
    """DataFrame(feature, group, wave, mapped); group in GROUPS or "all"; unmapped rows have group/wave None."""
    rows = []
    for f in features:
        wave = _wave(f)
        m = _LEAD.search(f)
        if f.startswith("VM_"):
            group = ALL
        elif m is None:
            group = None
        elif m.group(1) == "Global":
            group = "limb" if "AxisFront" in f or "AxisIndet" in f else ALL
        else:
            group = "limb" if m.group(1) in LIMB else m.group(1)
        ok = wave is not None and group is not None
        rows.append({"feature": f, "group": group if ok else None, "wave": wave if ok else None, "mapped": ok})
    return pd.DataFrame(rows)


def aggregate_cells(importance: pd.Series, region_map: pd.DataFrame) -> np.ndarray:
    """(7, 6) sum of feature importances per (group, wave); "all" features split equally over the 7 groups."""
    out = np.zeros((len(GROUPS), len(WAVES)))
    for _, r in region_map[region_map["mapped"]].iterrows():
        v = float(importance.get(r["feature"], 0.0))
        w = WAVES.index(r["wave"])
        if r["group"] == ALL:
            out[:, w] += v / len(GROUPS)
        else:
            out[GROUPS.index(r["group"]), w] += v
    return out


def lr_importance(pipeline, columns: list[str]) -> pd.Series:
    """|coefficient| of the standardised LR (= |coef| x feature std); missing-indicator terms are ignored.

    Coefficients are matched to features by the pipeline's output names, so a column dropped by the imputer (all-NaN
    in train) cannot shift importances onto the wrong feature; such a column gets 0."""
    coef = np.abs(pipeline.named_steps["lr"].coef_.ravel())
    names = list(pipeline[:-1].get_feature_names_out(columns))
    if len(names) != len(coef):
        raise ValueError(f"{len(names)} feature names vs {len(coef)} coefficients")
    by_name = dict(zip(names, coef, strict=True))
    return pd.Series([by_name.get(c, 0.0) for c in columns], index=columns, dtype=float)


def ebm_importance(ebm) -> pd.Series:
    """EBM term importances; an interaction's importance is split equally between its two features."""
    imp: dict[str, float] = {}
    for name, v in zip(ebm.term_names_, ebm.term_importances(), strict=True):
        parts = name.split(" & ")
        for p in parts:
            imp[p] = imp.get(p, 0.0) + float(v) / len(parts)
    return pd.Series(imp)


def unmapped_share(importance: pd.Series, region_map: pd.DataFrame) -> float:
    """Share of the total importance carried by features that are not mapped to a cell (age, sex, QT, RR, HR, QRS-T
    angle, LVH strain, ...); reported next to every region map so it is not read as complete."""
    tot = float(importance.abs().sum())
    if tot == 0:
        return float("nan")
    mapped = set(region_map.loc[region_map["mapped"], "feature"])
    return float(importance[[f not in mapped for f in importance.index]].abs().sum() / tot)


def region_importance(glassbox, class_idx: int, region_map: pd.DataFrame) -> tuple[np.ndarray, float]:
    """SPEC §7 entry point: (7, 6) importance per (group, wave) cell for one class, and the unmapped share.

    ``glassbox`` is an ``ecgxai.glassbox.models.GlassBox``: the LR features model uses |standardised coefficient|
    (``lr_importance``), the EBM its term importances with interactions split equally (``ebm_importance``).
    """
    est = glassbox.estimators[class_idx]
    if glassbox.name == "lr_features":
        imp = lr_importance(est, glassbox.columns)
    elif glassbox.name == "ebm_features":
        imp = ebm_importance(est)
    else:
        raise ValueError(f"no region importance for glass-box {glassbox.name!r}")
    return aggregate_cells(imp, region_map), unmapped_share(imp, region_map)
