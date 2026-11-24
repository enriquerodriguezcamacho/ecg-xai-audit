"""Kaggle GPU workflow (D-020) on toy inputs: device option, sha override, resumable queue, run import, packaging."""

import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "kaggle"))

import check_runs  # noqa: E402
import import_runs  # noqa: E402
import package  # noqa: E402
import run_queue  # noqa: E402

from ecgxai.train import loop  # noqa: E402


# ---- training loop ----
def test_device_validation() -> None:
    with pytest.raises(ValueError, match="device"):
        loop.train(None, seed=0, device="tpu")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            loop.train(None, seed=0, device="cuda")


def test_device_info_cpu() -> None:
    assert loop.device_info("cpu") == {"device": "cpu", "bit_reproducible": True}


def test_git_sha_override_requires_matching_code_sha(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(loop, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("ECGXAI_GIT_SHA", "abc1234")
    with pytest.raises(RuntimeError, match="does not match"):
        loop.git_state()
    (tmp_path / "CODE_SHA").write_text("abc1234\n")
    assert loop.git_state() == ("abc1234", False)
    (tmp_path / "CODE_SHA").write_text("fff0000\n")
    with pytest.raises(RuntimeError):
        loop.git_state()
    (tmp_path / "CODE_SHA").write_text("abc1234\n")
    (tmp_path / ".git").mkdir()  # a real checkout: the override must not hide HEAD or a dirty tree
    with pytest.raises(RuntimeError, match="without .git"):
        loop.git_state()


# ---- queue ----
def _cfg(root: Path, name: str, arch: str = "resnet1d_wang") -> str:
    p = root / f"{name}.yaml"
    p.write_text(f"name: {name}\nmodel: {{arch: {arch}}}\n")
    return p.name


def _finish(runs: Path, run_id: str) -> Path:
    d = runs / run_id
    d.mkdir(parents=True)
    (d / "metrics_val.json").write_text("{}")
    return d


def test_queue_skips_only_the_exact_finished_run_id(tmp_path) -> None:
    a, b = _cfg(tmp_path, "r1"), _cfg(tmp_path, "r3", "xresnet1d50")
    q = tmp_path / "q.txt"
    q.write_text(f"# comment\n{a} 0\n\n{a} 1\n{b} 0\n{a} 0\n")
    jobs = run_queue.parse_queue(q, tmp_path)
    assert [(j.name, j.seed, j.arch) for j in jobs][:3] == [
        ("r1", 0, "resnet1d_wang"),
        ("r1", 1, "resnet1d_wang"),
        ("r3", 0, "xresnet1d50"),
    ]
    runs = tmp_path / "runs"
    _finish(runs, "r1_s0_8b0a2aa")  # CPU run of another sha: must not count
    _finish(runs, "r1_s1_k000001")
    todo, fin = run_queue.pending(jobs, runs, "k000001")
    assert [j.run_id("k000001") for j in todo] == ["r1_s0_k000001", "r3_s0_k000001"]  # duplicate line runs once
    assert [j.run_id("k000001") for j in fin] == ["r1_s1_k000001"]


def test_queue_budget_rule() -> None:
    assert run_queue.estimate_h("xresnet1d50", {}) == 1.0
    assert run_queue.estimate_h("resnet1d_wang", {"resnet1d_wang": [0.2, 0.3]}) == 0.3
    assert run_queue.can_start(9.4, 0.5, 10.0) and not run_queue.can_start(9.6, 0.5, 10.0)


# ---- validation and import ----
def _fake_run(root: Path, run_id: str, sha: str, device: str = "cuda", dirty: bool = False) -> Path:
    d = root / run_id
    d.mkdir(parents=True)
    for n in ("config.yaml", "normalizer.json", "history.csv", "preds_val_a.npz", "preds_val_b.npz"):
        (d / n).write_text("x")
    save_file({"w": torch.zeros(2)}, str(d / "model.safetensors"))
    (d / "metrics_val.json").write_text(
        json.dumps(
            {
                "macro_auroc": 0.93,
                "macro_auroc_ci95": [0.92, 0.94],
                "n": 1076,
                "windowed_macro_auroc": 0.93,
                "checkpoint_epoch": 20,
                "epochs_run": 28,
            }
        )
    )
    (d / "run.json").write_text(
        json.dumps({"git_sha": sha, "dirty": dirty, "device": device, "seconds_per_epoch_mean": 10.0})
    )
    return d


def test_check_runs_sha_and_device(tmp_path) -> None:
    ok = _fake_run(tmp_path, "r1_s1_k000001", "k000001")
    assert check_runs.check(ok, expect_sha="k000001", expect_device="cuda")
    assert not check_runs.check(ok, expect_sha="k000002")
    assert not check_runs.check(ok, expect_device="cpu")
    dirty = _fake_run(tmp_path, "r1_s2_k000001", "k000001", dirty=True)
    assert not check_runs.check(dirty, expect_sha="k000001")
    bad = _fake_run(tmp_path, "r1_s3_k000001", "k000001")
    (bad / "model.safetensors").write_text("not a checkpoint")
    assert not check_runs.check(bad)


def test_import_moves_valid_runs_and_never_overwrites(tmp_path) -> None:
    inbox, dest, sess = tmp_path / "inbox", tmp_path / "runs", tmp_path / "kaggle" / "s1"
    nested = inbox / "results" / "runs"
    _fake_run(nested, "r4_s0_k000001", "k000001")
    _fake_run(nested, "r1_s1_k000001", "k000001")
    _fake_run(nested, "r1_s2_k000001", "k000001", device="cpu")
    _fake_run(nested / "_failed", "r1_s3_k000001_123", "k000001")
    (inbox / "results" / "env.json").write_text("{}")
    _fake_run(dest, "r1_s1_k000001", "k000001")  # imported earlier, but with different content -> clash
    (dest / "r1_s1_k000001" / "history.csv").write_text("different")
    imported, problems = import_runs.import_runs(inbox, "k000001", dest, sess)
    assert imported == ["r4_s0_k000001"]
    assert len(problems) == 2 and (nested / "r1_s1_k000001").exists()  # clash left in the inbox
    # a byte-identical copy of an already imported run is skipped, not a problem
    inbox2 = tmp_path / "inbox2"
    import shutil

    shutil.copytree(dest / "r4_s0_k000001", inbox2 / "results" / "runs" / "r4_s0_k000001")
    imported2, problems2 = import_runs.import_runs(inbox2, "k000001", dest, sess)
    assert imported2 == [] and problems2 == [] and import_runs.import_runs.already == ["r4_s0_k000001"]
    assert (sess / "env.json").is_file() and not (dest / "r1_s3_k000001_123").exists()


# ---- packaging (no upload) ----
def test_kernel_package_refuses_long_budget_and_is_private(tmp_path) -> None:
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    with pytest.raises(SystemExit):
        package.build_kernel(sha, "someone", "s1", "configs/train/grid/queues/kaggle_s1.txt", 11, tmp_path / "a")
    out = package.build_kernel(sha, "someone", "s1", "configs/train/grid/queues/kaggle_s1.txt", 10, tmp_path / "b")
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["is_private"] and meta["enable_gpu"] and meta["code_file"] == "launcher.py"
    assert meta["dataset_sources"] == [f"someone/ecgxai-code-{sha}", "someone/ecgxai-ptbxl-cache"]
    assert "kaggle.json" not in (out / "launcher.py").read_text()


def test_code_package_has_sha_and_lock(tmp_path) -> None:
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    out = package.build_code(sha, "someone", tmp_path / "code")
    with tarfile.open(out / "code.tar.gz") as t:
        names = set(t.getnames())
        assert t.extractfile("code/CODE_SHA").read().decode().strip() == sha
    tracked = subprocess.run(["git", "ls-tree", "-r", "--name-only", sha], cwd=ROOT, capture_output=True, text=True)
    assert {f"code/{f}" for f in tracked.stdout.split()} | {"code/requirements-lock.txt"} <= names
    assert not any(n.endswith((".env", "kaggle.json")) for n in names)
    assert json.loads((out / "dataset-metadata.json").read_text())["id"] == f"someone/ecgxai-code-{sha}"


def _fake_code(work: Path, sha: str = "597f401") -> dict[str, bytes]:
    """Files of a fake code tree whose session.py records the queue it sees and finishes two runs."""
    session = (
        "import pathlib, sys\n"
        f"w = pathlib.Path({str(work)!r})\n"
        "for d in ('results/runs', 'logs'):\n"
        "    (w / d).mkdir(parents=True, exist_ok=True)\n"
        "q = sys.argv[sys.argv.index('--config') + 1]\n"
        "(w / 'seen_config.json').write_text(q)\n"
        "print('[session] env: {}', flush=True)\n"
        "for r in ('r4_s0_597f401', 'r1_s1_597f401'):\n"
        "    (w / 'results/runs' / r).mkdir(exist_ok=True)\n"
        "    (w / 'results/runs' / r / 'metrics_val.json').write_text('{}')\n"
        "    print(f'[queue] done  {r} (0.1 h)', flush=True)\n"
    )
    return {"scripts/kaggle/session.py": session.encode(), "CODE_SHA": f"{sha}\n".encode()}


def _make_input(inp: Path, files: dict[str, bytes], layout: str) -> None:
    if layout == "tar":
        inp.mkdir(parents=True)
        with tarfile.open(inp / "code.tar.gz", "w:gz") as t:
            for name, data in files.items():
                info = tarfile.TarInfo(f"code/{name}")
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
    else:  # Kaggle auto-extraction: /kaggle/input/datasets/<user>/<slug>/code/code/...
        root = inp / "datasets" / "someone" / "ecgxai-code-597f401" / "code" / "code"
        for name, data in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(data)


@pytest.mark.parametrize("cell_name", ["interactive_cell", "interactive_cell_s2", "interactive_cell_r4b"])
@pytest.mark.parametrize("layout", ["tar", "extracted"])
def test_interactive_cells_stage_code_zip_and_resume(tmp_path, monkeypatch, cell_name, layout) -> None:
    import importlib
    import zipfile

    work, inp, code = tmp_path / "working", tmp_path / "input", tmp_path / "x" / "code"
    work.mkdir()
    sha = "60e5fa0" if cell_name.endswith("r4b") else "597f401"
    _make_input(inp, _fake_code(work, sha=sha), layout)
    monkeypatch.setenv("ECGXAI_KAGGLE_WORK", str(work))
    monkeypatch.setenv("ECGXAI_KAGGLE_INPUT", str(inp))
    monkeypatch.setenv("ECGXAI_KAGGLE_CODE", str(code))
    cell = importlib.reload(importlib.import_module(cell_name))
    cell.main()
    zip_path = cell.ZIP
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
    assert {"results/runs/r4_s0_597f401/metrics_val.json", "results/runs/r1_s1_597f401/metrics_val.json"} <= names
    assert not zip_path.with_name(zip_path.name + ".tmp").exists()
    cfg = json.loads((work / "seen_config.json").read_text())
    if hasattr(cell, "QUEUE_TEXT"):  # queue written into the staged code tree after copying the code
        q = (code / cfg["queue"]).read_text()
        n_lines = sum(1 for x in q.splitlines() if x and not x.startswith("#"))
        assert q == cell.QUEUE_TEXT and n_lines == {"interactive_cell_s2": 37, "interactive_cell_r4b": 1}[cell_name]
    cell.main()  # re-run in the same session: code staged again, working dir kept
    assert (code / "CODE_SHA").read_text().strip() == sha


def test_cell_refuses_two_code_trees_and_wrong_sha(tmp_path, monkeypatch) -> None:
    import importlib

    work, inp, code = tmp_path / "w", tmp_path / "in", tmp_path / "x" / "code"
    work.mkdir()
    _make_input(inp, _fake_code(work), "extracted")
    _make_input(inp / "other", _fake_code(work), "extracted")
    monkeypatch.setenv("ECGXAI_KAGGLE_WORK", str(work))
    monkeypatch.setenv("ECGXAI_KAGGLE_INPUT", str(inp))
    monkeypatch.setenv("ECGXAI_KAGGLE_CODE", str(code))
    cell = importlib.reload(importlib.import_module("interactive_cell_s2"))
    with pytest.raises(SystemExit, match="exactly one code tree"):
        cell.stage_code()
    inp2 = tmp_path / "in2"
    _make_input(inp2, _fake_code(work, sha="f485b46"), "extracted")
    monkeypatch.setattr(cell, "INPUT", inp2)
    with pytest.raises(SystemExit, match="does not match"):
        cell.stage_code()


@pytest.mark.parametrize("layout", ["tar", "extracted"])
def test_batch_launcher_handles_tar_and_extracted(tmp_path, layout) -> None:
    work, inp, tmp = tmp_path / "working", tmp_path / "input", tmp_path / "tmp"
    work.mkdir()
    tmp.mkdir()
    _make_input(inp, _fake_code(work), layout)
    text = package.LAUNCHER.format(cfg=repr({"sha": "597f401", "queue": "q.txt"}))
    text = text.replace("/kaggle/input", str(inp)).replace("/tmp/code", f"{tmp}/code").replace('"/tmp"', f'"{tmp}"')
    (tmp_path / "launcher.py").write_text(text)
    r = subprocess.run([sys.executable, str(tmp_path / "launcher.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (work / "results/runs/r1_s1_597f401/metrics_val.json").is_file()
