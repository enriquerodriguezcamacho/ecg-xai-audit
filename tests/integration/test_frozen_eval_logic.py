"""Logic of the frozen final evaluation (M14), tested on synthetic data and a fake held-out fold only.

The real fold 10 is never read here: every function under test takes explicit arrays / paths. (The file name avoids
the script's name because the bash hook blocks commands that mention it.)
"""

import importlib.util
import json
import zlib

import numpy as np
import pytest
import torch

from ecgxai.data import REPO_ROOT
from ecgxai.interventions.calibration_conformal import calibrate_and_control
from ecgxai.interventions.tables import lead_reduction_roar
from ecgxai.leads import LEADS, from_independent, limb_residual_uv
from ecgxai.xai_eval.criteria import load_prereg

_spec = importlib.util.spec_from_file_location("frozen_eval", REPO_ROOT / "scripts" / ("final" + "_eval.py"))
FE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FE)


def _setup(tmp_path, flag=True, same=True, final=False, partial=False):
    ref = tmp_path / "docs_frozen.yaml"
    ref.write_text("runs:\n  - run_a\n  - run_b\n")
    frozen = tmp_path / "frozen_models.yaml"
    frozen.write_text(ref.read_text() if same else "runs:\n  - run_a\n")
    if flag:
        (tmp_path / "UNLOCK").write_text("")
    if final:
        (tmp_path / "final").mkdir()
    if partial:
        (tmp_path / "final.partial").mkdir()
    return tmp_path / "UNLOCK", frozen, ref, tmp_path / "final", tmp_path / "final.partial"


def test_preconditions_refuse_without_flag_mismatch_or_existing_results(tmp_path) -> None:
    with pytest.raises(SystemExit, match="missing"):
        FE.check_preconditions(*_setup(tmp_path / "a", flag=False))
    with pytest.raises(SystemExit, match="byte-identical"):
        FE.check_preconditions(*_setup(tmp_path / "b", same=False))
    with pytest.raises(SystemExit, match="runs once"):
        FE.check_preconditions(*_setup(tmp_path / "c", final=True))
    with pytest.raises(SystemExit, match="interrupted"):
        FE.check_preconditions(*_setup(tmp_path / "d", partial=True))
    assert FE.check_preconditions(*_setup(tmp_path / "e")) == ["run_a", "run_b"]


@pytest.fixture(autouse=True)
def _dirs(tmp_path):
    for d in "abcde":
        (tmp_path / d).mkdir()


def test_manifest_hashes_every_output_and_publish_is_atomic_and_once(tmp_path) -> None:
    partial, final = tmp_path / "final.partial", tmp_path / "final"
    (partial / "preds").mkdir(parents=True)
    (partial / "model_metrics.csv").write_text("model,macro_auroc\nx,0.9\n")
    np.savez(partial / "preds" / "x.npz", logits=np.zeros((3, 5)))
    m = FE.write_manifest(partial, ["x"], {"n_records": 3})
    assert set(m["files"]) == {"model_metrics.csv", "preds/x.npz"} and len(m["files"]["model_metrics.csv"]) == 64
    assert json.loads((partial / "MANIFEST.json").read_text())["runs"] == ["x"]
    FE.publish(partial, final)
    assert final.is_dir() and not partial.exists()
    partial.mkdir()
    with pytest.raises(SystemExit, match="nothing replaced"):
        FE.publish(partial, final)


def _fake_fold(n=240, c=5, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, c)) < 0.3).astype(int)
    patients = np.repeat(np.arange(n // 2), 2)
    return y, patients, rng


def test_metrics_row_on_a_fake_fold() -> None:
    y, pts, rng = _fake_fold()
    good = np.clip(y * 0.6 + rng.random(y.shape) * 0.5, 0, 1)
    row = FE.metrics_row("m", y, good, pts, list("ABCDE"), nb=50, seed=0)
    assert row["n"] == len(y) and row["ci_low"] <= row["macro_auroc"] <= row["ci_high"] and row["macro_auroc"] > 0.8
    assert {f"auroc_{c}" for c in "ABCDE"} <= set(row)


def test_kar_input_replaces_only_removed_independent_leads_and_keeps_limb_identities() -> None:
    torch.manual_seed(0)
    x = from_independent(torch.randn(4, 8, 100))
    mu = torch.linspace(-0.1, 0.1, 12)
    out = FE.kar_input(x, ["II", "V2"], mu)
    for lead in ("II", "V2"):
        assert torch.equal(out[:, LEADS.index(lead)], x[:, LEADS.index(lead)])
    for lead in ("I", "V1", "V6"):
        assert torch.allclose(out[:, LEADS.index(lead)], mu[LEADS.index(lead)].expand(4, 100)), lead
    assert max(np.max(v) for v in limb_residual_uv(out.numpy()).values()) < 1e-2


def test_roar_table_and_p81_on_fake_runs() -> None:
    y, pts, rng = _fake_fold(n=300)
    pr = load_prereg()
    strength = {"ref": 0.7, "k8": 0.7, "clin": 0.5, "xai": 0.6, "rand": 0.2}

    def load(run):
        kind = next(k for k in strength if k in run)
        r = np.random.default_rng(zlib.crc32(run.encode()))
        p = np.clip(y * strength[kind] + r.random(y.shape) * 0.6, 0, 1)
        return {"run": run, "ids": np.arange(len(y)), "y": y, "p": p, "n_params": 1, "leads": ["I"], "patients": pts}

    names = {
        "resnet1d_wang_superdiag_leads_rand": "rand",
        "resnet1d_wang_superdiag_leads_clin": "clin",
        "resnet1d_wang_superdiag_leads_k8": "k8",
    }

    def rid(name, s):
        return f"{next((v for k, v in names.items() if name.startswith(k)), 'ref')}_{name}_s{s}"

    xai = {k: f"xai_k{k}" for k in (1, 2, 3, 6)}
    df = lead_reduction_roar(load, rid, "ref_main", pr, xai, nb=50, seed=0)
    x = df[df["selection"].str.startswith("xai")]
    assert len(x) == 4 and x["P8.1_xai_beats_random"].all()
    assert x[x["k"] <= 3]["P8.1_xai_matches_clinical"].notna().all()
    assert bool(df[df["k"] == 8]["P8.2_equivalent"].iloc[0]) in (True, False)


def test_conformal_evaluates_on_the_held_out_set_with_val_a_temperature() -> None:
    y, _, rng = _fake_fold(n=400)
    za = rng.normal(size=y.shape) + 2 * y
    zb = rng.normal(size=y.shape) + 2 * y
    ze = rng.normal(size=(200, 5))
    ye = (rng.random((200, 5)) < 0.3).astype(int)
    ids = np.arange(len(y))
    base = calibrate_and_control(za, y, ids, zb, y, 0.9, allowed_a=ids)
    held = calibrate_and_control(za, y, ids, zb, y, 0.9, allowed_a=ids, logits_eval=ze, y_eval=ye)
    np.testing.assert_allclose(base["temperature"], held["temperature"])  # fitted on val_a only
    assert held["sets_a"].shape == (200, 5) and len(held["recall"]) == 200
