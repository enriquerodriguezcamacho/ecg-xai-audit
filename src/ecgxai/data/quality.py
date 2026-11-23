"""Signal-quality flags from the PTB-XL free-text quality columns (SPEC §2.3)."""

import pandas as pd

QUALITY_SOURCE = {
    "static": "static_noise",
    "burst": "burst_noise",
    "drift": "baseline_drift",
    "electrodes": "electrodes_problems",
}


def quality_flags(meta: pd.DataFrame) -> pd.DataFrame:
    """Record-level quality flags: a flag is set when its free-text column is non-empty.

    Parameters
    ----------
    meta : pd.DataFrame
        PTB-XL metadata (index ecg_id) with the quality text columns and ``pacemaker``.

    Returns
    -------
    pd.DataFrame
        Same index; bool columns ``static, burst, drift, electrodes, noisy`` (any of the four), ``paced``.
    """
    out = pd.DataFrame(index=meta.index)
    for flag, col in QUALITY_SOURCE.items():
        out[flag] = meta[col].fillna("").astype(str).str.strip().ne("")
    out["noisy"] = out[list(QUALITY_SOURCE)].any(axis=1)
    out["paced"] = meta["pacemaker"].fillna("").astype(str).str.strip().ne("")
    return out
