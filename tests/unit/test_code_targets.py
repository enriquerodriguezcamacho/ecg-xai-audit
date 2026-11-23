"""Single-SCP-code localisation targets (D-016: the LAFB slot uses the code LAFB alone, not LAFB/LPFB)."""

import numpy as np
import pandas as pd
import pytest

from ecgxai.data.labels import LOCALISATION_CODE_TARGETS, LOCALISATION_SUBCLASSES, code_targets
from ecgxai.data.probes import build_probes, target_column, with_code_targets


def _meta() -> pd.DataFrame:
    codes = [{"LAFB": 100.0}, {"LPFB": 100.0}, {"LAFB": 50.0, "IRBBB": 100.0}, {"NORM": 100.0}, {"LAFB": 15.0}]
    return pd.DataFrame({"scp_codes": codes}, index=pd.Index([10, 11, 12, 13, 14], name="ecg_id"))


def test_code_targets_single_code_and_likelihood() -> None:
    y = code_targets(_meta(), ("LAFB", "LPFB"))
    assert y.dtype == np.uint8 and y.shape == (5, 2)
    assert y[:, 0].tolist() == [1, 0, 1, 0, 1]  # LPFB never counts as LAFB
    assert y[:, 1].tolist() == [0, 1, 0, 0, 0]
    assert code_targets(_meta(), ("LAFB",), min_likelihood=50.0)[:, 0].tolist() == [1, 0, 1, 0, 0]


def test_lafb_slot_is_the_code() -> None:
    assert "LAFB" in LOCALISATION_SUBCLASSES and LOCALISATION_CODE_TARGETS == {"LAFB": "LAFB"}


def test_with_code_targets_and_target_column() -> None:
    meta = pd.DataFrame({"sub_IMI": [True, False, False, False, False]}, index=_meta().index)
    out = with_code_targets(meta, _meta(), {"LAFB": "LAFB"})
    assert out["code_LAFB"].tolist() == [True, False, True, False, True]
    assert target_column(out, "IMI") == "sub_IMI" and target_column(out, "LAFB") == "code_LAFB"
    assert "code_LAFB" not in meta.columns  # pure
    with pytest.raises(ValueError, match="not a diagnostic subclass"):
        target_column(out, "NOPE")


def test_with_code_targets_refuses_subclass_clash_and_missing_ids() -> None:
    meta = pd.DataFrame({"sub_LAFB": [False] * 5}, index=_meta().index)
    with pytest.raises(ValueError, match="clash"):
        with_code_targets(meta, _meta(), {"LAFB": "LAFB"})
    small = _meta().iloc[:3]
    with pytest.raises(ValueError, match="missing"):
        with_code_targets(pd.DataFrame(index=_meta().index), small, {"LAFB": "LAFB"})


def test_build_probes_uses_code_column() -> None:
    rng = np.random.default_rng(1)
    n = 400
    idx = pd.Index(np.arange(1000, 1000 + n), name="ecg_id")
    meta = pd.DataFrame(index=idx)
    for c in ("NORM", "MI", "STTC", "CD", "HYP"):
        meta[f"y_{c}"] = rng.random(n) < 0.35
    meta["sub_IMI"] = rng.random(n) < 0.2
    meta["code_LAFB"] = rng.random(n) < 0.2
    ids = idx.to_numpy()
    splits = {"train": ids[:0], "val_a": ids[: n // 2], "val_b": ids[:0], "test": ids[n // 2 :]}
    import ecgxai.data.probes as P

    old = P.N_RANK
    P.N_RANK = 10
    try:
        p = build_probes(meta, splits, subclasses=("IMI", "LAFB"))
    finally:
        P.N_RANK = old
    lafb = [i for i, c in p["probe_val_sub"] if c == "LAFB"]
    assert 0 < len(lafb) <= 15 and meta.loc[lafb, "code_LAFB"].all() and set(lafb) <= set(splits["val_a"])
