"""Labels and metadata from raw PTB-XL (SPEC §2.3, §2.4; acceptance counts of M2)."""

import numpy as np
import pytest

from ecgxai.data import RAW_PTBXL
from ecgxai.data.labels import (
    SUPERCLASSES,
    load_metadata,
    load_scp,
    subdiag_targets,
    superdiag_targets,
)
from ecgxai.data.quality import quality_flags

pytestmark = pytest.mark.skipif(not (RAW_PTBXL / "ptbxl_database.csv").is_file(), reason="raw PTB-XL absent")

# Wagner et al. 2020 (PTB-XL paper), records per superclass before dropping (all likelihoods)
EXPECTED = {"NORM": 9514, "MI": 5469, "STTC": 5235, "CD": 4898, "HYP": 2649}


@pytest.fixture(scope="module")
def meta_scp():
    return load_metadata(RAW_PTBXL), load_scp(RAW_PTBXL)


def test_metadata_columns(meta_scp) -> None:
    meta, _ = meta_scp
    assert meta.index.name == "ecg_id" and meta.index.is_unique and len(meta) == 21799
    assert meta["age_clipped"].max() <= 90 and not (meta["age_clipped"] == 300).any()
    assert (meta.loc[meta["age"] == 300, "age_clipped"] == 90).all()
    assert set(meta["sex_label"].unique()) == {"male", "female"}
    assert (meta["sex_label"] == "male").sum() == 11354  # sex 0, measured in M1 (docs/decisions.md)
    assert set(meta["age_bin"].dropna().unique()) <= {"<40", "40-59", "60-79", ">=80"}


def test_superclass_counts(meta_scp) -> None:
    meta, scp = meta_scp
    y = superdiag_targets(meta, scp)
    assert y.shape == (len(meta), 5) and y.dtype == np.uint8
    counts = dict(zip(SUPERCLASSES, y.sum(axis=0).tolist(), strict=True))
    assert counts == EXPECTED, counts
    n_none = int((y.sum(axis=1) == 0).sum())
    assert 300 <= n_none <= 500, n_none  # SPEC §2.4: about 410 records without a superclass


def test_min_likelihood_reduces_positives(meta_scp) -> None:
    meta, scp = meta_scp
    assert superdiag_targets(meta, scp, 100.0).sum() < superdiag_targets(meta, scp, 0.0).sum()


def test_subclasses(meta_scp) -> None:
    meta, scp = meta_scp
    y, names = subdiag_targets(meta, scp)
    assert len(names) == 23 and names == sorted(names) and y.shape == (len(meta), 23)
    # ASMI belongs to AMI (M1): every ASMI record is AMI-positive
    asmi = meta["scp_codes"].map(lambda d: "ASMI" in d).to_numpy()
    assert y[asmi, names.index("AMI")].all()


def test_quality_flags(meta_scp) -> None:
    meta, _ = meta_scp
    q = quality_flags(meta)
    assert list(q.columns) == ["static", "burst", "drift", "electrodes", "noisy", "paced"]
    assert q.dtypes.eq(bool).all() and (q.index == meta.index).all()
    assert (q["noisy"] == q[["static", "burst", "drift", "electrodes"]].any(axis=1)).all()
    assert q["paced"].sum() == meta["pacemaker"].notna().sum()
