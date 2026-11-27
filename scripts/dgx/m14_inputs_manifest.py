"""Inputs of the DGX M14 chain (D-043): Q6, run_m14.sh, run_m14_post_unlock.sh, the frozen final evaluation,
make_tables --final and check_outputs --area final.

uv run python scripts/dgx/m14_inputs_manifest.py write              -> docs/m14_inputs_manifest.json (laptop)
uv run python scripts/dgx/m14_inputs_manifest.py pack <out.tar.gz>  -> the "upload" files (laptop)
python scripts/dgx/m14_inputs_manifest.py verify <repo root>        -> exit 1 on any missing / different file (DGX)
python scripts/dgx/m14_inputs_manifest.py link <main repo> <worktree>   -> hard-link the DGX-resident store files
python scripts/dgx/m14_inputs_manifest.py only-manifest <worktree>  -> exit 1 if results/ holds unlisted files

Sections (paths relative to results/ unless stated):
- upload: produced on the laptop, shipped in m14_state.tar.gz: the 42 frozen runs (config, checkpoint, normaliser,
  history, fold-9 predictions: thresholds, temperature, conformal calibration and the ThresholdOptimizer are
  fitted from these at run time, on fold 9 only), results/glassbox (models fitted on train, chosen on val_a),
  probe_ids.json, main_run.txt, the lead ranking (rank_val), the IG-baseline selection (probe_val), the R9 val_a
  population terms, the train-statistics cache;
- dgx_resident: already on the DGX, verified only: the official GPU attribution store of the development probe sets
  (computed there, D-035) and, relative to the repo root, the data cache (data/processed, also checked against
  configs/kaggle/cache_manifest.sha256 by bootstrap.sh) and the PTB-XL+ Uni-G feature file.
Nothing from fold 10 is listed for upload: no fold-10 predictions, probe_test maps or results/final. Fold-10 labels
exist on the DGX only inside its own data cache, which the frozen evaluation reads after the unlock.
"""

import hashlib
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs" / "m14_inputs_manifest.json"
R1 = "resnet1d_wang_superdiag_s0_597f401"
R9 = [f"resnet1d_wang_superdiag_artifact_rho{r}_s{s}_597f401" for r in ("0.0", "0.5", "0.9") for s in (0, 1)]
GPU_STORE_RUNS = [
    *(f"resnet1d_wang_superdiag_s{s}_597f401" for s in range(5)),
    "xresnet1d50_superdiag_s0_597f401",
    "resnet1d_wang_subdiag_s0_597f401",
]
FORBIDDEN = ("probe_test", "final", "_m14", "preds_test")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_runs(root: Path) -> list[str]:
    return [
        ln.strip()[2:]
        for ln in (root / "docs" / "M14_frozen_models.yaml").read_text().splitlines()
        if ln.strip().startswith("- ")
    ]


def upload_paths(root: Path) -> list[Path]:
    res = root / "results"
    files = []
    for r in frozen_runs(root):
        files += sorted(p for p in (res / "runs" / r).rglob("*") if p.is_file())
    files += sorted(p for p in (res / "glassbox").rglob("*") if p.is_file())
    files += [
        res / "probe_ids.json",
        res / "main_run.txt",
        res / "global" / "lead_ranking.json",
        res / "xai_eval" / R1 / "probe_val" / "ig_baseline_selection.json",
        res / "xai" / "_train_stats.npz",
    ]
    files += [res / "reliance" / r / "population.json" for r in R9]
    return files


def dgx_resident_paths(root: Path) -> tuple[list[Path], list[Path]]:
    res = root / "results"
    store = sorted(p for r in GPU_STORE_RUNS for p in (res / "xai" / r).rglob("*.npz"))
    data = sorted(p for p in (root / "data" / "processed").rglob("*") if p.is_file())
    data.append(root / "data" / "raw" / "ptbxl_plus" / "1.0.1" / "features" / "unig_features.csv")  # glass-box
    data += [root / "data" / "raw" / "ptbxl" / "1.0.3" / f for f in ("ptbxl_database.csv", "scp_statements.csv")]
    return store, data


def write() -> None:
    up = upload_paths(ROOT)
    store, data = dgx_resident_paths(ROOT)
    bad = [str(p) for p in up if any(f in str(p.relative_to(ROOT / "results")) for f in FORBIDDEN)]
    if bad:
        raise SystemExit(f"fold-10 / final paths must not be uploaded: {bad}")
    missing = [str(p) for p in up + store + data if not p.is_file()]
    if missing:
        raise SystemExit(f"missing locally: {missing[:10]}")

    def entry(p, base):
        return {"path": str(p.relative_to(base)), "sha256": sha256(p), "bytes": p.stat().st_size}

    m = {
        "upload": [entry(p, ROOT / "results") for p in up],
        "dgx_resident": {
            "results": [entry(p, ROOT / "results") for p in store],
            "repo": [entry(p, ROOT) for p in data],
        },
        "derived_at_run_time_from_upload": [
            "per-class thresholds (val_a predictions)",
            "temperature (val_a)",
            "conformal CRC (conformal half of fold 9)",
            "ThresholdOptimizer (val_a)",
            "KAR subsets (lead ranking + seeded random subsets)",
        ],
    }
    MANIFEST.write_text(json.dumps(m, indent=1) + "\n")
    print(
        f"[manifest] {MANIFEST}: upload {len(m['upload'])} files "
        f"({sum(e['bytes'] for e in m['upload']) / 2**20:.0f} MiB), dgx_resident "
        f"{len(m['dgx_resident']['results'])} store + {len(m['dgx_resident']['repo'])} data files"
    )


def pack(out: Path) -> None:
    m = json.loads(MANIFEST.read_text())
    with tarfile.open(out, "w:gz") as t:
        for e in m["upload"]:
            p = ROOT / "results" / e["path"]
            if sha256(p) != e["sha256"]:
                raise SystemExit(f"{p} changed since the manifest was written")
            t.add(p, arcname=f"results/{e['path']}")
    print(f"[manifest] {out}: {out.stat().st_size / 2**20:.0f} MiB")


def link(main: Path, root: Path) -> None:
    """Hard-link ONLY the manifest's DGX-resident store files from ``main``/results into ``root``/results (never whole
    run directories, so no other split of the DGX store enters the worktree)."""
    m = json.loads((root / "docs" / "m14_inputs_manifest.json").read_text())
    for e in m["dgx_resident"]["results"]:
        src, dst = main / "results" / e["path"], root / "results" / e["path"]
        if not src.is_file():
            raise SystemExit(f"{src} missing on the DGX")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.hardlink_to(src)
    print(f"[manifest] linked {len(m['dgx_resident']['results'])} store files")


def only_manifest(root: Path) -> None:
    """Exit 1 if results/ holds any file that is not on the manifest (stale outputs, fold-10 maps, a flag file)."""
    m = json.loads((root / "docs" / "m14_inputs_manifest.json").read_text())
    listed = {e["path"] for e in m["upload"] + m["dgx_resident"]["results"]}
    extra = sorted(
        str(p.relative_to(root / "results"))
        for p in (root / "results").rglob("*")
        if p.is_file() and str(p.relative_to(root / "results")) not in listed
    )
    for x in extra[:20]:
        print(f"[manifest] UNEXPECTED {x}")
    print(f"[manifest] {len(extra)} files in results/ not on the manifest")
    sys.exit(1 if extra else 0)


def verify(root: Path) -> None:
    m = json.loads((root / "docs" / "m14_inputs_manifest.json").read_text())
    checks = [(root / "results" / e["path"], e) for e in m["upload"] + m["dgx_resident"]["results"]]
    checks += [(root / e["path"], e) for e in m["dgx_resident"]["repo"]]
    bad = [
        f"{e['path']}: {'missing' if not p.is_file() else 'sha256 differs'}"
        for p, e in checks
        if not p.is_file() or sha256(p) != e["sha256"]
    ]
    for b in bad:
        print(f"[manifest] FAIL {b}")
    print(f"[manifest] {len(checks) - len(bad)}/{len(checks)} files verified")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "write":
        write()
    elif cmd == "pack":
        pack(Path(sys.argv[2]))
    elif cmd == "verify":
        verify(Path(sys.argv[2]))
    elif cmd == "link":
        link(Path(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == "only-manifest":
        only_manifest(Path(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
