"""Read 100 raw PTB-XL records with wfdb, reorder by ``sig_name`` and check III = II - I (SPEC §2.2, M1).

Uses an explicit skip on the raw CSV instead of the ``data`` marker: conftest skips ``data`` tests while
data/processed/ is absent, and this test only needs data/raw/.
"""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from ecgxai.data import RAW_PTBXL, REPO_ROOT, lead_permutation, read_raw_record
from ecgxai.leads import LEADS

P99_BOUND_UV = 20.0  # SPEC §2.2 "hold" bound; never relaxed here

pytestmark = pytest.mark.skipif(
    not (RAW_PTBXL / "ptbxl_database.csv").is_file(), reason="data/raw/ptbxl/1.0.3 is absent (run `make data`)"
)


def _sample() -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location("data_checks", REPO_ROOT / "scripts" / "data_checks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    meta = pd.read_csv(RAW_PTBXL / "ptbxl_database.csv")
    return mod.sample_train_records(meta, mod.N_SIG_NAME)


def test_lead_order_and_einthoven() -> None:
    sample = _sample()
    assert len(sample) == 100
    residuals = []
    for fn in sample["filename_lr"]:
        x, sig_name = read_raw_record(fn)
        perm = lead_permutation(sig_name)
        assert sorted(perm) == list(range(12)), f"{fn}: {sig_name}"
        assert [sig_name[p].upper() for p in perm] == [lead.upper() for lead in LEADS]
        assert x.shape == (12, 1000)
        r = x[LEADS.index("III")] - (x[LEADS.index("II")] - x[LEADS.index("I")])
        residuals.append(np.abs(r) * 1000.0)
    p99 = float(np.percentile(np.concatenate(residuals), 99))
    assert p99 <= P99_BOUND_UV, f"measured p99 |III-(II-I)| = {p99:.3f} µV > {P99_BOUND_UV} µV on 100 records"
