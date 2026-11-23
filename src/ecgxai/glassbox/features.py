"""Tabular features for the glass-box baselines: PTB-XL+ Uni-G features + age + sex (SPEC §7).

Uni-G is missing for 4 records (M1); those rows stay NaN and are imputed inside the fitted pipelines (train medians).
"""

import numpy as np
import pandas as pd

from ecgxai.data import RAW_PTBXL_PLUS

UNIG = RAW_PTBXL_PLUS / "features" / "unig_features.csv"


def load_features(meta: pd.DataFrame, ids: np.ndarray) -> pd.DataFrame:
    """Feature table for ``ids`` (row order kept).

    Parameters
    ----------
    meta : pd.DataFrame
        Cache metadata (index ecg_id) with ``age_clipped`` and ``sex_label``.
    ids : np.ndarray
        ecg_ids.

    Returns
    -------
    pd.DataFrame
        Index ecg_id; Uni-G feature columns, ``age`` (clipped at 90) and ``sex_female`` (0/1).
    """
    unig = pd.read_csv(UNIG, index_col="ecg_id")
    out = unig.reindex(np.asarray(ids)).astype(np.float64)
    out["age"] = meta.loc[ids, "age_clipped"].to_numpy(float)
    out["sex_female"] = (meta.loc[ids, "sex_label"] == "female").to_numpy(float)
    return out
