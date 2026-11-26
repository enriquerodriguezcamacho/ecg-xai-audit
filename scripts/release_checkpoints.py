"""Publish and fetch the frozen checkpoints (M17).

uv run python scripts/release_checkpoints.py --pack --out <dir>      # maintainer: build the release asset
uv run python scripts/release_checkpoints.py --fetch                 # anyone: `make fetch-checkpoints`
uv run python scripts/release_checkpoints.py --fetch --from <dir>    # same, from a local copy of the asset

The asset ``checkpoints_v1.0.tar.gz`` holds results/runs/<run_id>/ for every run listed in
docs/M14_frozen_models.yaml (config, weights, normaliser, history, validation metrics and predictions on fold 9; no
fold-10 output) plus results/checkpoints_manifest.sha256 with one line per file. A sibling ``.sha256`` file holds the
checksum of the archive. Fetching downloads both from the GitHub release (``--tag``, ``--repo``), checks the archive
checksum, refuses unsafe members (absolute paths, "..", anything outside results/runs/ and the manifest), extracts,
and verifies every file against the manifest. An existing file is kept if it is byte-identical; a different one stops
the fetch (nothing is overwritten).
"""

import argparse
import hashlib
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from ecgxai.data import REPO_ROOT

ASSET = "checkpoints_v1.0.tar.gz"
MANIFEST = "results/checkpoints_manifest.sha256"
REPO = "enriquerodriguezcamacho/ecg-xai-audit"
TAG = "v1.0"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_runs(root: Path) -> list[str]:
    lines = (root / "docs" / "M14_frozen_models.yaml").read_text().splitlines()
    return [ln.strip()[2:] for ln in lines if ln.strip().startswith("- ")]


def pack(root: Path, out: Path) -> Path:
    """Write the asset and its .sha256 into ``out``; every frozen run must exist under root/results/runs."""
    files = []
    for r in frozen_runs(root):
        d = root / "results" / "runs" / r
        if not (d / "model.safetensors").is_file():
            raise SystemExit(f"{d}: missing checkpoint")
        files += sorted(p for p in d.rglob("*") if p.is_file())
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        man = Path(tmp) / "checkpoints_manifest.sha256"
        man.write_text("".join(f"{sha256(p)}  {p.relative_to(root)}\n" for p in files))
        asset = out / ASSET
        with tarfile.open(asset, "w:gz") as t:
            for p in files:
                t.add(p, arcname=str(p.relative_to(root)))
            t.add(man, arcname=MANIFEST)
    (out / f"{ASSET}.sha256").write_text(f"{sha256(asset)}  {ASSET}\n")
    print(
        f"[release] {asset} ({asset.stat().st_size / 2**20:.0f} MiB, {len(files)} files, {len(frozen_runs(root))} runs)"
    )
    return asset


def _download(src: str | None, name: str, dst: Path, repo: str, tag: str) -> Path:
    target = dst / name
    if src:
        shutil.copy(Path(src) / name, target)
    else:
        url = f"https://github.com/{repo}/releases/download/{tag}/{name}"
        print(f"[release] downloading {url}")
        with (
            urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "release_checkpoints"})) as r,
            open(target, "wb") as f,
        ):
            shutil.copyfileobj(r, f)
    return target


def safe_members(t: tarfile.TarFile) -> list[tarfile.TarInfo]:
    out = []
    for m in t.getmembers():
        parts = Path(m.name).parts
        if m.name.startswith("/") or ".." in parts or not (m.isfile() or m.isdir()):
            raise SystemExit(f"unsafe member {m.name}")
        if not (m.name == MANIFEST or m.name.startswith("results/runs/")):
            raise SystemExit(f"unexpected member {m.name}")
        out.append(m)
    return out


def fetch(root: Path, src: str | None = None, repo: str = REPO, tag: str = TAG) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        asset = _download(src, ASSET, tmp, repo, tag)
        expected = _download(src, f"{ASSET}.sha256", tmp, repo, tag).read_text().split()[0]
        if sha256(asset) != expected:
            raise SystemExit(f"{ASSET}: checksum mismatch")
        stage = tmp / "x"
        with tarfile.open(asset) as t:
            t.extractall(stage, members=safe_members(t), filter="data")
        lines = [ln.split(None, 1) for ln in (stage / MANIFEST).read_text().splitlines() if ln.strip()]
        for h, rel in lines:
            if sha256(stage / rel) != h:
                raise SystemExit(f"{rel}: checksum mismatch inside the archive")
        clashes = [rel for _, rel in lines if (root / rel).exists() and sha256(root / rel) != sha256(stage / rel)]
        if clashes:
            raise SystemExit(
                f"{len(clashes)} files exist locally with different content (nothing written): {clashes[:3]}"
            )
        new = 0
        for _, rel in lines:
            if not (root / rel).exists():
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(stage / rel, root / rel)
                new += 1
        (root / MANIFEST).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(stage / MANIFEST, root / MANIFEST)
    print(f"[release] {len(lines)} files verified, {new} written under results/runs (existing identical files kept)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pack", action="store_true")
    g.add_argument("--fetch", action="store_true")
    ap.add_argument("--out", type=Path, help="--pack: output directory")
    ap.add_argument("--from", dest="src", help="--fetch: local directory holding the asset and its .sha256")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    if a.pack:
        if a.out is None:
            sys.exit("--pack needs --out")
        pack(REPO_ROOT, a.out)
    else:
        fetch(REPO_ROOT, a.src, a.repo, a.tag)


if __name__ == "__main__":
    main()
