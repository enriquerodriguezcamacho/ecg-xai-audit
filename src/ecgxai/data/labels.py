"""PTB-XL metadata and diagnostic targets (SPEC §2.3).

Superclass / subclass aggregation follows Wagner et al. 2020 (PTB-XL, Sci. Data) and Strodthoff et al. 2021
(re-implemented from the paper description): a record is positive for a (super/sub)class if any of its SCP codes with
``diagnostic == 1`` maps to it with likelihood >= ``min_likelihood``.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd

SUPERCLASSES: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")
# Names verified in M1: "LAFB" is not a subclass (PTB-XL has "LAFB/LPFB"). Human decision D-016: the LAFB slot uses
# the SCP code LAFB alone (LOCALISATION_CODE_TARGETS), the other five are diagnostic subclasses.
LOCALISATION_SUBCLASSES: tuple[str, ...] = ("IMI", "AMI", "CLBBB", "CRBBB", "LVH", "LAFB")
LOCALISATION_CODE_TARGETS: dict[str, str] = {"LAFB": "LAFB"}  # localisation target name -> single SCP code
# D-016 (accepted limitation): the subclass model has no LAFB-only output; the LAFB slot explains the LAFB/LPFB logit.
LOCALISATION_LOGIT: dict[str, str] = {"LAFB": "LAFB/LPFB"}  # probe class name -> model output name, when they differ
SEX_CODING: dict[int, str] = {0: "male", 1: "female"}  # measured in M1 (docs/decisions.md, day-1 rows)
AGE_BINS: tuple[tuple[float, float, str], ...] = (
    (0, 40, "<40"),
    (40, 60, "40-59"),
    (60, 80, "60-79"),
    (80, 999, ">=80"),
)
AGE_CODE_90_PLUS = 300  # PTB-XL codes age >= 90 as 300


def load_metadata(root: Path) -> pd.DataFrame:
    """Read ``ptbxl_database.csv`` with derived demographic columns.

    Parameters
    ----------
    root : Path
        PTB-XL 1.0.3 root.

    Returns
    -------
    pd.DataFrame
        Index ``ecg_id`` (N_all rows). Adds ``age_clipped`` (300 -> 90), ``sex_label`` ("male"/"female"),
        ``age_bin`` (SPEC §11 bins) and parses ``scp_codes`` into dicts code -> likelihood.
    """
    meta = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    meta["scp_codes"] = meta["scp_codes"].map(ast.literal_eval)
    meta["age_clipped"] = meta["age"].where(meta["age"] != AGE_CODE_90_PLUS, 90.0).clip(upper=90.0)
    unknown = set(meta["sex"].unique()) - set(SEX_CODING)
    if unknown:
        raise ValueError(f"unexpected sex codes {unknown}")
    meta["sex_label"] = meta["sex"].map(SEX_CODING)
    meta["age_bin"] = age_bins(meta["age_clipped"])
    return meta


def age_bins(age: pd.Series) -> pd.Series:
    """Map ages (years) to the labels of ``AGE_BINS``; NaN stays NaN."""
    edges = [b[0] for b in AGE_BINS] + [AGE_BINS[-1][1]]
    return pd.cut(age, bins=edges, right=False, labels=[b[2] for b in AGE_BINS]).astype(object)


def load_scp(root: Path) -> pd.DataFrame:
    """Read ``scp_statements.csv`` (index = SCP code)."""
    return pd.read_csv(root / "scp_statements.csv", index_col=0)


def _targets(meta: pd.DataFrame, mapping: dict[str, str], names: list[str], min_likelihood: float) -> np.ndarray:
    col = {n: k for k, n in enumerate(names)}
    y = np.zeros((len(meta), len(names)), dtype=np.uint8)
    for r, codes in enumerate(meta["scp_codes"]):
        for code, lik in codes.items():
            if code in mapping and lik >= min_likelihood:
                y[r, col[mapping[code]]] = 1
    return y


def superdiag_targets(meta: pd.DataFrame, scp: pd.DataFrame, min_likelihood: float = 0.0) -> np.ndarray:
    """Multi-hot superclass targets.

    Returns
    -------
    np.ndarray
        Shape (N, 5), uint8, columns ``SUPERCLASSES``, rows in ``meta`` order.
    """
    diag = scp[scp["diagnostic"] == 1]
    return _targets(meta, diag["diagnostic_class"].to_dict(), list(SUPERCLASSES), min_likelihood)


def subdiag_targets(meta: pd.DataFrame, scp: pd.DataFrame, min_likelihood: float = 0.0) -> tuple[np.ndarray, list[str]]:
    """Multi-hot diagnostic-subclass targets.

    Returns
    -------
    y : np.ndarray
        Shape (N, K), uint8, K = number of diagnostic subclasses (23 in PTB-XL 1.0.3).
    names : list[str]
        Sorted subclass names (column order).
    """
    diag = scp[scp["diagnostic"] == 1]
    names = sorted(diag["diagnostic_subclass"].unique().tolist())
    return _targets(meta, diag["diagnostic_subclass"].to_dict(), names, min_likelihood), names


def code_targets(meta: pd.DataFrame, codes: tuple[str, ...], min_likelihood: float = 0.0) -> np.ndarray:
    """Multi-hot targets for single SCP codes (D-016), with the same likelihood rule as the class targets.

    Codes are taken as given (no ``diagnostic == 1`` filter); the only caller passes the diagnostic code LAFB.

    Parameters
    ----------
    meta : pd.DataFrame
        Output of ``load_metadata`` (parsed ``scp_codes``).
    codes : tuple[str, ...]
        SCP codes, one column each.
    min_likelihood : float
        A code counts when its likelihood is >= this value.

    Returns
    -------
    np.ndarray
        Shape (N, len(codes)), uint8, rows in ``meta`` order.
    """
    return _targets(meta, {c: c for c in codes}, list(codes), min_likelihood)
