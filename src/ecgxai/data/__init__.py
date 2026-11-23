"""Raw PTB-XL access (SPEC §2). Lead order is always resolved by channel name, never by index."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import wfdb

from ecgxai.leads import LEADS

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_PTBXL = REPO_ROOT / "data" / "raw" / "ptbxl" / "1.0.3"
RAW_PTBXL_PLUS = REPO_ROOT / "data" / "raw" / "ptbxl_plus" / "1.0.1"


def lead_permutation(sig_name: Sequence[str]) -> list[int]:
    """Channel indices that reorder a record's channels into ``LEADS`` order, matched by name (case-insensitive).

    Parameters
    ----------
    sig_name : Sequence[str]
        Channel names as read by wfdb (PTB-XL writes e.g. ``AVR``).

    Returns
    -------
    list[int]
        ``perm`` of length 12 such that ``signal[:, perm]`` (or ``x[perm]`` for (12, T)) is in ``LEADS`` order.

    Raises
    ------
    ValueError
        If a name is unknown or duplicated, or a lead of ``LEADS`` is missing.
    """
    canon = {lead.upper(): lead for lead in LEADS}
    names = [str(s).strip().upper() for s in sig_name]
    unknown = [n for n in names if n not in canon]
    if unknown:
        raise ValueError(f"unknown channel names {unknown} in {list(sig_name)}")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate channel names in {list(sig_name)}")
    missing = [lead for lead in LEADS if lead.upper() not in names]
    if missing:
        raise ValueError(f"missing leads {missing} in {list(sig_name)}")
    return [names.index(lead.upper()) for lead in LEADS]


def read_raw_record(filename: str, root: Path = RAW_PTBXL, fs: int = 100) -> tuple[np.ndarray, tuple[str, ...]]:
    """Read one PTB-XL record with wfdb and reorder its channels into ``LEADS`` by name.

    Parameters
    ----------
    filename : str
        Record path relative to ``root`` without extension (``filename_lr`` column, e.g. ``records100/00000/00001_lr``).
    root : Path
        Dataset root.
    fs : int
        Expected sampling frequency in Hz.

    Returns
    -------
    x : np.ndarray
        Shape (12, T), float64, mV, lead order ``LEADS``.
    sig_name : tuple[str, ...]
        Channel names in file order, as read.
    """
    signal, fields = wfdb.rdsamp(str(root / filename))
    if fields["fs"] != fs:
        raise ValueError(f"{filename}: fs {fields['fs']} != {fs}")
    units = {str(u).lower() for u in fields["units"]}
    if units != {"mv"}:
        raise ValueError(f"{filename}: units {fields['units']} are not mV")
    sig_name = tuple(fields["sig_name"])
    perm = lead_permutation(sig_name)
    return np.asarray(signal, dtype=np.float64)[:, perm].T.copy(), sig_name
