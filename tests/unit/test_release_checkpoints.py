"""Release asset of the frozen checkpoints: pack, verified fetch, no overwrite, unsafe archives refused."""

import importlib.util
import tarfile

import pytest

from ecgxai.data import REPO_ROOT

_spec = importlib.util.spec_from_file_location("release_checkpoints", REPO_ROOT / "scripts" / "release_checkpoints.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def _fake_repo(root, runs=("run_a", "run_b")):
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "M14_frozen_models.yaml").write_text("runs:\n" + "".join(f"  - {r}\n" for r in runs))
    for r in runs:
        d = root / "results" / "runs" / r
        d.mkdir(parents=True)
        (d / "model.safetensors").write_bytes(r.encode() * 100)
        (d / "metrics_val.json").write_text('{"macro_auroc": 0.9}')
    return root


def test_pack_and_fetch_round_trip(tmp_path) -> None:
    src = _fake_repo(tmp_path / "src")
    R.pack(src, tmp_path / "out")
    dst = tmp_path / "dst"
    (dst / "docs").mkdir(parents=True)
    R.fetch(dst, str(tmp_path / "out"))
    for r in ("run_a", "run_b"):
        assert (dst / "results/runs" / r / "model.safetensors").read_bytes() == r.encode() * 100
    assert (dst / R.MANIFEST).is_file()
    R.fetch(dst, str(tmp_path / "out"))  # idempotent: identical files are kept
    (dst / "results/runs/run_a/metrics_val.json").write_text("changed")
    with pytest.raises(SystemExit, match="different content"):
        R.fetch(dst, str(tmp_path / "out"))


def test_checksum_and_unsafe_members_are_refused(tmp_path) -> None:
    src = _fake_repo(tmp_path / "src")
    out = tmp_path / "out"
    R.pack(src, out)
    (out / f"{R.ASSET}.sha256").write_text("0" * 64 + f"  {R.ASSET}\n")
    with pytest.raises(SystemExit, match="checksum mismatch"):
        R.fetch(tmp_path / "dst", str(out))
    bad = tmp_path / "bad"
    bad.mkdir()
    evil = tmp_path / "evil.txt"
    evil.write_text("x")
    with tarfile.open(bad / R.ASSET, "w:gz") as t:
        t.add(evil, arcname="../evil.txt")
    (bad / f"{R.ASSET}.sha256").write_text(f"{R.sha256(bad / R.ASSET)}  {R.ASSET}\n")
    with pytest.raises(SystemExit, match="unsafe member"):
        R.fetch(tmp_path / "dst2", str(bad))


def test_pack_requires_every_frozen_checkpoint(tmp_path) -> None:
    src = _fake_repo(tmp_path / "src")
    (src / "results/runs/run_b/model.safetensors").unlink()
    with pytest.raises(SystemExit, match="missing checkpoint"):
        R.pack(src, tmp_path / "out")
