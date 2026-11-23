"""The only place where splits are made (SPEC §2.4, .claude/rules/data-leakage.md)."""

import numpy as np
import pandas as pd

TRAIN_FOLDS = tuple(range(1, 9))
VAL_FOLD = 9
TEST_FOLD = 10


def make_splits(meta: pd.DataFrame, seed: int = 0) -> dict[str, np.ndarray]:
    """Patient-disjoint splits.

    train = folds 1-8; fold 9 is split 50/50 by ``patient_id`` (patients shuffled with ``seed``) into val_a / val_b;
    test = fold 10. Records without any superclass (``has_superclass`` False) are dropped.

    Parameters
    ----------
    meta : pd.DataFrame
        Index ecg_id; columns ``patient_id``, ``strat_fold``, ``has_superclass``.
    seed : int
        Seed of the fold-9 patient shuffle.

    Returns
    -------
    dict[str, np.ndarray]
        Keys ``train, val_a, val_b, test`` -> sorted ecg_ids (int64).
    """
    if "has_superclass" not in meta.columns:
        raise ValueError("meta needs a has_superclass column (built by ecgxai.data.cache)")
    keep = meta[meta["has_superclass"].astype(bool)]
    fold = keep["strat_fold"]
    val = keep[fold == VAL_FOLD]
    patients = np.sort(val["patient_id"].unique())
    rng = np.random.default_rng(seed)
    patients = patients[rng.permutation(len(patients))]
    half = set(patients[: len(patients) // 2].tolist())
    in_a = val["patient_id"].isin(half)

    def ids(index: pd.Index) -> np.ndarray:
        return np.sort(index.to_numpy(dtype=np.int64))

    return {
        "train": ids(keep.index[fold.isin(TRAIN_FOLDS)]),
        "val_a": ids(val.index[in_a]),
        "val_b": ids(val.index[~in_a]),
        "test": ids(keep.index[fold == TEST_FOLD]),
    }
