# ecg-xai-audit — Kaggle session 2 (D-029): rest of the grid in the same interactive session. Paste as ONE cell.
# Generated from scripts/kaggle/interactive_cell.py + configs/train/grid/queues/kaggle_s2.txt (queue written into the
# 597f401 code tree at run time; the code itself is unchanged).
# Inputs attached in the editor: datasets ecgxai-code-597f401 and ecgxai-ptbxl-cache; accelerator GPU; internet ON.
# Same as the batch session: code sha 597f401, cache sha256 manifest check (abort on mismatch), torch choice, the
# resumable runner on every visible GPU (budget 9 h). /kaggle/working/results_s2.zip is rebuilt (atomically) after the
# environment check and after every finished or failed run, so it can be downloaded at any time. Re-running the cell
# in the same session resumes: finished runs in /kaggle/working/results/runs are skipped.
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

CFG = {
    "name": "s2-interactive",
    "sha": "597f401",
    "queue": "configs/train/grid/queues/kaggle_s2.txt",
    "budget_hours": 9.0,  # session started 18:15; interactive sessions stop at 12 h
    "benchmark": False,
    "torch_pin": "2.15.0",
    "torch_indices": [f"https://download.pytorch.org/whl/{c}" for c in ("cu130", "cu129", "cu128", "cu126")],
}
WORK = Path(os.environ.get("ECGXAI_KAGGLE_WORK", "/kaggle/working"))
INPUT = Path(os.environ.get("ECGXAI_KAGGLE_INPUT", "/kaggle/input"))
CODE = Path(os.environ.get("ECGXAI_KAGGLE_CODE", "/tmp/code"))  # session.py itself expects /tmp/code
ZIP = WORK / "results_s2.zip"  # cumulative: also contains the session-1 runs
QUEUE_TEXT = """
# Kaggle session 2 (D-029): rest of the full pre-registered grid (D-020), written by the interactive cell into the
# 597f401 code tree at run time. Priority order. Format: <config> <seed>. R4 and R1 s1 finished in session 1.
# 1. GPU s0 runs that unblock XAI (main model, localisation model, second architecture)
configs/train/resnet1d_wang_superdiag.yaml 0
configs/train/grid/resnet1d_wang_subdiag.yaml 0
configs/train/xresnet1d50_superdiag.yaml 0
# 2. R1 seeds 2-4
configs/train/resnet1d_wang_superdiag.yaml 2
configs/train/resnet1d_wang_superdiag.yaml 3
configs/train/resnet1d_wang_superdiag.yaml 4
# 3. R9 artefact control, rho {0, 0.9, 0.5} x seeds {0, 1}
configs/train/grid/resnet1d_wang_superdiag_artifact_rho0.0.yaml 0
configs/train/grid/resnet1d_wang_superdiag_artifact_rho0.9.yaml 0
configs/train/grid/resnet1d_wang_superdiag_artifact_rho0.5.yaml 0
configs/train/grid/resnet1d_wang_superdiag_artifact_rho0.0.yaml 1
configs/train/grid/resnet1d_wang_superdiag_artifact_rho0.9.yaml 1
configs/train/grid/resnet1d_wang_superdiag_artifact_rho0.5.yaml 1
# 4. R5 lead subsets: clinical, random (2 per k), own k=8 (XAI subsets after M8)
configs/train/grid/resnet1d_wang_superdiag_leads_clin_k1.yaml 0
configs/train/grid/resnet1d_wang_superdiag_leads_clin_k2.yaml 0
configs/train/grid/resnet1d_wang_superdiag_leads_clin_k3.yaml 0
configs/train/grid/resnet1d_wang_superdiag_leads_rand_k1_1.yaml 0
configs/train/grid/resnet1d_wang_superdiag_leads_rand_k1_2.yaml 0
configs/train/grid/resnet1d_wang_superdiag_leads_rand_k2_1.yaml 0
configs/train/grid/resnet1d_wang_superdiag_leads_rand_k2_2.yaml 0
configs/train/grid/resnet1d_wang_superdiag_leads_rand_k3_1.yaml 0
configs/train/grid/resnet1d_wang_superdiag_leads_rand_k3_2.yaml 0
configs/train/grid/resnet1d_wang_superdiag_leads_rand_k6_1.yaml 0
configs/train/grid/resnet1d_wang_superdiag_leads_rand_k6_2.yaml 0
configs/train/grid/resnet1d_wang_superdiag_leads_k8.yaml 0
# 5. R6 reweighting and R7 noise augmentation, seeds 0-2
configs/train/grid/resnet1d_wang_superdiag_reweight.yaml 0
configs/train/grid/resnet1d_wang_superdiag_noiseaug.yaml 0
configs/train/grid/resnet1d_wang_superdiag_reweight.yaml 1
configs/train/grid/resnet1d_wang_superdiag_noiseaug.yaml 1
configs/train/grid/resnet1d_wang_superdiag_reweight.yaml 2
configs/train/grid/resnet1d_wang_superdiag_noiseaug.yaml 2
# 6. recovered seeds: R2 s1-2, R3 s1-2
configs/train/grid/resnet1d_wang_subdiag.yaml 1
configs/train/grid/resnet1d_wang_subdiag.yaml 2
configs/train/xresnet1d50_superdiag.yaml 1
configs/train/xresnet1d50_superdiag.yaml 2
# 7. level 2, if time remains: R8 band-pass, seeds 0-2
configs/train/grid/resnet1d_wang_superdiag_bandpass.yaml 0
configs/train/grid/resnet1d_wang_superdiag_bandpass.yaml 1
configs/train/grid/resnet1d_wang_superdiag_bandpass.yaml 2
"""
ZIP_TRIGGERS = ("[session] env:", "[queue] done", "[queue] FAILED", "[queue] budget", "[queue] finished", "ABORT")


def zip_results() -> None:
    """results/ and logs/ of the working dir into results_s2.zip; written to a temp file and renamed (atomic)."""
    tmp = ZIP.parent / (ZIP.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for d in ("results", "logs"):
            for p in sorted((WORK / d).rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(WORK).as_posix())
    os.replace(tmp, ZIP)
    runs = sorted(p.parent.name for p in (WORK / "results" / "runs").glob("*/metrics_val.json"))
    print(f"[cell] {ZIP} updated ({ZIP.stat().st_size / 1e6:.1f} MB; finished runs: {runs})", flush=True)


def stage_code() -> None:
    """Put the code at CODE: extract code.tar.gz if exactly one exists, else (Kaggle auto-extracts archives) copy the
    unique tree that contains scripts/kaggle/session.py; then check CODE_SHA against CFG["sha"]."""
    if CODE.exists():  # a re-run in the same session: rebuild code + cache links, keep /kaggle/working
        shutil.rmtree(CODE)
    tars = glob.glob(str(INPUT / "**" / "code.tar.gz"), recursive=True)
    if len(tars) > 1:
        raise SystemExit(f"attach exactly one code dataset (ecgxai-code-{CFG['sha']}); found {tars}")
    if tars:
        with tarfile.open(tars[0]) as t:
            t.extractall(CODE.parent, filter="data")
        if not CODE.is_dir():
            raise SystemExit(f"{tars[0]} has no top-level code/ directory")
    else:
        roots = sorted(
            {
                Path(p).parents[2]
                for p in glob.glob(str(INPUT / "**" / "scripts" / "kaggle" / "session.py"), recursive=True)
            }
        )
        if len(roots) != 1:
            raise SystemExit(f"expected exactly one code tree (scripts/kaggle/session.py) under {INPUT}; found {roots}")
        shutil.copytree(roots[0], CODE)
    sha = (CODE / "CODE_SHA").read_text().strip()
    if not sha.startswith(CFG["sha"]):
        raise SystemExit(f"CODE_SHA {sha} does not match the session sha {CFG['sha']}")
    print(f"[cell] code {sha} staged at {CODE}", flush=True)


def main() -> None:
    stage_code()
    qpath = CODE / CFG["queue"]
    qpath.parent.mkdir(parents=True, exist_ok=True)
    qpath.write_text(QUEUE_TEXT)
    print(
        f"[cell] queue {CFG['queue']}: {sum(1 for x in QUEUE_TEXT.splitlines() if x and not x.startswith('#'))} lines"
    )
    proc = subprocess.Popen(
        [sys.executable, str(CODE / "scripts" / "kaggle" / "session.py"), "--config", json.dumps(CFG)],
        cwd=CODE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
        if any(t in line for t in ZIP_TRIGGERS):
            zip_results()
    proc.wait()
    zip_results()
    print(f"[cell] session exit code {proc.returncode}", flush=True)


if __name__ == "__main__" or "ipykernel" in sys.modules:
    main()
