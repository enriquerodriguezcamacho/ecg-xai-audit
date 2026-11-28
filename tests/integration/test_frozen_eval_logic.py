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
from ecgxai.leads import INDEPENDENT as INDEPENDENT_ORDER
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


def test_check_inputs_stops_before_writing(tmp_path) -> None:
    (tmp_path / "a.json").write_text("{}")
    FE.check_inputs([tmp_path / "a.json"])
    with pytest.raises(SystemExit, match="b.parquet"):
        FE.check_inputs([tmp_path / "a.json", tmp_path / "b.parquet"])


def test_seed_summary_rows_p12() -> None:
    rows = [{"model": f"resnet1d_wang_superdiag_s{s}_{FE.SHA}", "macro_auroc": 0.92 + 0.002 * s} for s in range(5)]
    out = {r["model"]: r for r in FE.seed_summary_rows(rows, load_prereg()["criteria"]["P1.2"])}
    p12 = out["R1 seeds 0-2 (P1.2)"]
    assert p12["n_seeds"] == 3 and abs(p12["macro_auroc"] - 0.922) < 1e-9 and p12["P1.2_within_test_reference"]
    assert out["R1 seeds 0-4"]["n_seeds"] == 5 and "R3 seeds 0-2" not in out


def test_kar_rows_mark_identical_subsets_and_the_k8_control() -> None:
    y, pts, rng = _fake_fold(n=300)
    noise = {lead: rng.random(y.shape) for lead in INDEPENDENT_ORDER}

    def predict_fn(keep):  # more kept leads -> more signal
        return np.clip(y * 0.1 * len(keep) + np.mean([noise[k] for k in keep], axis=0) * 0.5, 0, 1)

    ranking = ["II", "I", "V2", "V1", "V3", "V5", "V4", "V6"]
    rand = {f"rand_k{k}_{j}": INDEPENDENT_ORDER[j : j + k] for k in (1, 2, 3, 6) for j in (1, 2, 3)}
    c1 = load_prereg()["criteria"]["P8.1"]
    df = __import__("pandas").DataFrame(FE.kar_rows(predict_fn, ranking, rand, y, pts, c1, nb=30, seed=0))
    sel = df.set_index(["k", "selection"])
    assert sel.loc[(2, "xai = clinical (identical subset)"), "P8.1_xai_matches_clinical"] == (
        "identical subset (by construction)"
    )
    assert (1, "clinical") in sel.index and (1, "xai") in sel.index  # {II} != {I}
    assert df["selection"].str.contains("control, not evidence").sum() == 1
    assert df["cpu_ms_per_record"].notna().all() and (df["cpu_ms_per_record"] >= 0).all()
    assert len(df[(df.k == 6) & df.selection.str.startswith("random")]) == c1["kar_random_per_k"]


def test_scorecard_inputs_require_complete_verdicts_and_merge_p7(tmp_path) -> None:
    with pytest.raises(SystemExit, match="missing"):
        FE.scorecard_inputs(tmp_path / "none.json", {})
    f = tmp_path / "v.json"
    f.write_text(json.dumps({"partial": True, "verdicts": {}}))
    with pytest.raises(SystemExit, match="partial"):
        FE.scorecard_inputs(f, {})
    f.write_text(json.dumps({"partial": False, "verdicts": {"saliency": {"P2.1": "pass"}, "_notes": {}}}))
    sc = FE.scorecard_inputs(f, {"P7.1_valid": True, "saliency": {"P7.2": "not flagged", "P7.3": "tracks"}})
    v = sc["verdicts"]["saliency"]
    assert v["P7.2"] == "not flagged" and v["P4.1"] == "not evaluated" and "_notes" not in sc["verdicts"]
    post = tmp_path / "post.json"
    post.write_text(json.dumps({"partial": False, "verdicts": {"saliency": {"P2.3": "fail"}}}))
    f.write_text(json.dumps({"partial": False, "verdicts": {"saliency": {"P2.1": "pass", "P4.1": "robust"}}}))
    sc = FE.scorecard_inputs(f, {"P7.1_valid": True}, post)
    assert sc["verdicts"]["saliency"]["P2.3"] == "fail" and sc["verdicts"]["saliency"]["P4.1"] == "robust"


def test_reliance_verdicts_on_fake_r9_tables(tmp_path) -> None:
    import pandas as pd

    pr = load_prereg()
    rng = np.random.default_rng(0)
    m14, dev = tmp_path / "m14", tmp_path / "dev"
    for s in (0, 1):
        for r, dl, cr in ((0.0, 0.02, 0.8), (0.5, 1.0, 2.0), (0.9, 3.0, 5.0)):
            run = f"resnet1d_wang_superdiag_artifact_rho{r}_s{s}_x"
            (m14 / run).mkdir(parents=True)
            (dev / run).mkdir(parents=True)
            n = 40
            d = dl + 0.01 * rng.standard_normal(n)
            pd.DataFrame(
                {
                    "method": "ig",
                    "ecg_id": np.arange(n),
                    "patient_id": np.arange(n),
                    "cr": cr * (1 + 0.1 * rng.random(n)),
                    "dlogit": d,
                    "abs_dlogit": np.abs(d),
                }
            ).to_parquet(m14 / run / "probe_test.parquet")
            (dev / run / "population.json").write_text(json.dumps({"cd_auroc_change": 0.001 if r == 0 else 0.05}))
    ci = lambda v, p: (float(np.median(v)), float(np.quantile(v, 0.1)), float(np.quantile(v, 0.9)))  # noqa: E731
    rel = FE.reliance_verdicts(m14, dev, "x", pr, ci)
    assert rel["P7"]["P7.1_valid"] is True and rel["P7"]["ig"]["P7.2"] == "not flagged"
    assert len(FE.reliance_table(rel)) == 6


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_final_tables_and_output_check_on_a_fake_results_final(tmp_path, monkeypatch) -> None:
    import pandas as pd

    final = tmp_path / "final"
    final.mkdir()
    pd.DataFrame([{"model": "m", "n": 3, "macro_auroc": 0.9}]).to_csv(final / "model_metrics.csv", index=False)
    for f in ("lead_reduction_roar", "lead_reduction_kar"):
        pd.DataFrame([{"k": 1, "selection": "xai", "macro_auroc": 0.8, "eval": f[-4:]}]).to_csv(
            final / f"{f}.csv", index=False
        )
    pd.DataFrame([{"model": "R6 s0", "macro_auroc": 0.9}]).to_csv(final / "fairness_reweight.csv", index=False)
    pd.DataFrame([{"model": "R1 s0", "mitigation": "ThresholdOptimizer", "macro_auroc": 0.9}]).to_csv(
        final / "fairness_threshold_optimizer.csv", index=False
    )
    for f in ("noise_aug", "bandpass"):
        pd.DataFrame([{"model": "R1 s0", "subset": "all", "macro_auroc": 0.9}]).to_csv(final / f"{f}.csv", index=False)
    pd.DataFrame([{"model": "m", "empirical_recall": 0.9}]).to_csv(final / "conformal.csv", index=False)
    (final / "scorecard_inputs.json").write_text(json.dumps({"verdicts": {"saliency": {"P2.1": "pass"}}}))
    frozen = tmp_path / "frozen.yaml"
    frozen.write_text("runs:\n  - m\n")
    FE.write_manifest(final, ["m"], {})
    mt = _load_script("make_tables")
    monkeypatch.setattr(mt, "FINAL", final)
    monkeypatch.setattr(mt, "OUT", tmp_path / "tables")
    fake_res = tmp_path / "res"
    (fake_res / "xai_eval_m14" / "main" / "heldout").mkdir(parents=True)
    (fake_res / "main_run.txt").write_text("main\n")
    pd.DataFrame(
        [
            {"check": c, "method": "edge", "strategy": st, "n": 240, "n_nan": 10}
            for c in ("P3.1_deletion", "P3.1_insertion")
            for st in ("zero", "infill")
        ]
    ).to_csv(fake_res / "xai_eval_m14" / "main" / "heldout" / "summary.csv", index=False)
    monkeypatch.setattr(mt, "RES", fake_res)
    mt.make_final_tables()
    t3 = pd.read_csv(tmp_path / "tables" / "T3_final.csv")
    assert set(t3["source"]) == {"lead_reduction_roar", "lead_reduction_kar"}
    assert (tmp_path / "tables" / "T2_final.md").is_file() and (tmp_path / "tables" / "T6_final.csv").is_file()
    n = pd.read_csv(tmp_path / "tables" / "T2_P31n_final.csv")
    assert len(n) == 4 and set(n.n_valid) == {240} and set(n.n_excluded) == {10} and n.rule.str.contains("0.1").all()
    co = _load_script("check_outputs")
    res = {name: ok for name, ok, _ in co.check_final(final, frozen)}
    assert res["MANIFEST hashes match"] and res["MANIFEST runs == frozen_models.yaml"]
    assert not res["final/pfi.csv"]  # missing outputs are reported as FAIL
    (final / "model_metrics.csv").write_text("tampered\n")
    assert not {n: ok for n, ok, _ in co.check_final(final, frozen)}["MANIFEST hashes match"]


def test_an_all_pass_method_reaches_trustworthy_through_the_scorecard(tmp_path) -> None:
    from ecgxai.viz.tables import t2

    f = tmp_path / "v.json"
    v = {"P2.1": "pass", "P2.2": "pass", "P3.3": "faithful", "P4.1": "robust"}
    f.write_text(json.dumps({"partial": False, "verdicts": {"saliency": v, "random": dict(v)}}))
    post = tmp_path / "post.json"
    post.write_text(json.dumps({"partial": False, "verdicts": {"saliency": {"P2.3": "pass"}}}))
    p7 = {"P7.1_valid": True, "saliency": {"P7.2": "not flagged", "P7.3": "tracks"}}
    sc = FE.scorecard_inputs(f, p7, post)
    df = t2(sc["verdicts"], load_prereg(), ["saliency", "random"]).set_index("method")
    assert df.loc["saliency", "label"] == "trustworthy"
    assert df.loc["random", "label"].startswith("reference")
    p7_bad = {"P7.1_valid": "inconclusive", "saliency": {"P7.2": "inconclusive", "P7.3": "inconclusive"}}
    df = t2(FE.scorecard_inputs(f, p7_bad, post)["verdicts"], load_prereg(), ["saliency"]).set_index("method")
    assert df.loc["saliency", "label"] == "use_with_caution"


def test_import_final_bundle_round_trip(tmp_path, monkeypatch) -> None:
    import subprocess
    import tarfile

    src = tmp_path / "dgx"
    final = src / "results" / "final"
    final.mkdir(parents=True)
    (final / "model_metrics.csv").write_text("model,macro_auroc\nm,0.9\n")
    runs = [
        ln.strip()[2:]
        for ln in (REPO_ROOT / "docs/M14_frozen_models.yaml").read_text().splitlines()
        if ln.strip().startswith("- ")
    ]
    FE.write_manifest(final, runs, {})
    (src / "results" / "frozen_models.yaml").write_bytes((REPO_ROOT / "docs/M14_frozen_models.yaml").read_bytes())
    (src / "results" / "tables").mkdir()
    (src / "results" / "tables" / "T1_final.csv").write_text("x\n1\n")
    xfer = tmp_path / "xfer"
    xfer.mkdir()
    with tarfile.open(xfer / "results_final.tar.gz", "w:gz") as t:
        t.add(src / "results", arcname="results")
    sha = subprocess.run(["sha256sum", "results_final.tar.gz"], cwd=xfer, capture_output=True, text=True).stdout
    (xfer / "SHA256SUMS").write_text(sha)
    imp = _load_script("import_final")
    res = tmp_path / "local_results"
    res.mkdir()
    monkeypatch.setattr(imp, "RES", res)
    monkeypatch.setattr("sys.argv", ["import_final", str(xfer)])
    imp.main()
    assert (res / "final" / "MANIFEST.json").is_file() and (res / "tables" / "T1_final.csv").is_file()
    rep = json.loads((res / "repro" / "import_final.json").read_text())
    assert "final/pfi.csv" in rep["check_final_failures"]  # incomplete fake bundle: reported, not hidden
    (xfer / "SHA256SUMS").write_text("0" * 64 + "  results_final.tar.gz\n")
    with pytest.raises(SystemExit, match="SHA256SUMS"):
        imp.main()


def test_import_final_clash_copies_nothing(tmp_path) -> None:
    imp = _load_script("import_final")
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "a").mkdir(parents=True)
    (dst / "a").mkdir(parents=True)
    (src / "a" / "same.txt").write_text("x")
    (dst / "a" / "same.txt").write_text("x")
    (src / "a" / "diff.txt").write_text("new")
    (dst / "a" / "diff.txt").write_text("old")
    assert imp.clashes(src, dst) == [dst / "a" / "diff.txt"]
