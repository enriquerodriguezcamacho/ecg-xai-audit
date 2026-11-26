"""Probe sets (SPEC §2.4). results/probe_ids.json is write-once; these tests read it, never regenerate it."""

import json

import numpy as np
import pytest

from ecgxai.data import REPO_ROOT
from ecgxai.data.probes import PROBE_PATH, build_probes, probe_sha256, target_column, with_code_targets

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def ctx():
    from ecgxai.data import RAW_PTBXL
    from ecgxai.data.cache import load_meta
    from ecgxai.data.labels import LOCALISATION_CODE_TARGETS, load_metadata
    from ecgxai.data.splits import make_splits

    meta = with_code_targets(load_meta(), load_metadata(RAW_PTBXL), LOCALISATION_CODE_TARGETS)
    return meta, make_splits(meta)


def test_unknown_subclass_is_refused(ctx) -> None:
    meta, splits = ctx
    with pytest.raises(ValueError, match="not a diagnostic subclass"):
        build_probes(meta, splits, subclasses=("IMI", "NOT_A_SUBCLASS"))


def test_build_is_deterministic_and_label_based(ctx) -> None:
    meta, splits = ctx
    a = build_probes(meta, splits, subclasses=("IMI", "AMI"))
    b = build_probes(meta, splits, subclasses=("IMI", "AMI"))
    assert a == b
    _check(a, meta, splits, subclasses=("IMI", "AMI"))


def _check(p: dict, meta, splits, subclasses) -> None:
    val_a, test = set(splits["val_a"]), set(splits["test"])
    for key, pool, n in (("probe_val", val_a, 25), ("probe_test", test, 50)):
        pairs = p[key]
        ids = [i for i, _ in pairs]
        assert len(ids) == len(set(ids)) and set(ids) <= pool
        for cls in ("MI", "STTC", "CD", "HYP", "NORM"):
            sel = [i for i, c in pairs if c == cls]
            assert len(sel) == n, (key, cls, len(sel))
            assert meta.loc[sel, f"y_{cls}"].all()
        norm = [i for i, c in pairs if c == "NORM"]
        assert (meta.loc[norm, [f"y_{c}" for c in ("MI", "STTC", "CD", "HYP")]].sum(axis=1) == 0).all()
    for key, pool, n in (("probe_val_sub", val_a, 15), ("probe_test_sub", test, 30)):
        for cls in subclasses:
            sel = [i for i, c in p[key] if c == cls]
            assert 0 < len(sel) <= n and set(sel) <= pool
            assert meta.loc[sel, target_column(meta, cls)].all()
    assert len(p["rank_val"]) == 500 and set(p["rank_val"]) <= val_a
    assert p["seed"] == 0


@pytest.mark.skipif(
    not PROBE_PATH.is_file(), reason="results/probe_ids.json not written yet (open issue, docs/dev/PROGRESS.md)"
)
def test_probe_ids_hash(ctx) -> None:
    meta, splits = ctx
    p = json.loads(PROBE_PATH.read_text())
    assert p["sha256"] == probe_sha256(p)
    progress = (REPO_ROOT / "docs/dev/PROGRESS.md").read_text()
    assert f"probe_ids.json sha256: {p['sha256']}" in progress
    subs = tuple(dict.fromkeys(c for _, c in p["probe_val_sub"]))
    _check(p, meta, splits, subclasses=subs)
    assert p == build_probes(meta, splits, subclasses=subs)  # the frozen file is what the current code builds
    assert np.isin([i for i, _ in p["probe_val"]], splits["val_a"]).all()
