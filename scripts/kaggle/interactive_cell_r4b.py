# ecg-xai-audit — Kaggle exploratory R4b (D-031): one run, interactive session. Paste as ONE cell.
# Generated from scripts/kaggle/interactive_cell_s2.py with the queue configs/train/grid/queues/kaggle_r4b.txt (also in
# the 60e5fa0 code tree; rewritten identically at run time).
# Inputs attached in the editor: datasets ecgxai-code-60e5fa0 and ecgxai-ptbxl-cache ONLY; accelerator GPU; internet ON.
# Same as the batch session: code sha 60e5fa0, cache sha256 manifest check (abort on mismatch), torch choice, the
# resumable runner on every visible GPU (budget 3 h). /kaggle/working/results_r4b.zip is rebuilt (atomically) after the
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
    "name": "r4b-interactive",
    "sha": "60e5fa0",
    "queue": "configs/train/grid/queues/kaggle_r4b.txt",
    "budget_hours": 3.0,  # one run, ~1-1.2 h expected (D-031)
    "benchmark": False,
    "torch_pin": "2.15.0",
    "torch_indices": [f"https://download.pytorch.org/whl/{c}" for c in ("cu130", "cu129", "cu128", "cu126")],
}
WORK = Path(os.environ.get("ECGXAI_KAGGLE_WORK", "/kaggle/working"))
INPUT = Path(os.environ.get("ECGXAI_KAGGLE_INPUT", "/kaggle/input"))
CODE = Path(os.environ.get("ECGXAI_KAGGLE_CODE", "/tmp/code"))  # session.py itself expects /tmp/code
ZIP = WORK / "results_r4b.zip"
QUEUE_TEXT = """
# Exploratory R4b (D-031): not launched; needs a code dataset of a commit that contains this config and the
# config rule. Format: <config> <seed>
configs/train/exploratory/resnet1d_wang_superdiag_shuffled_memorize.yaml 0
"""
ZIP_TRIGGERS = ("[session] env:", "[queue] done", "[queue] FAILED", "[queue] budget", "[queue] finished", "ABORT")


def zip_results() -> None:
    """results/ and logs/ of the working dir into results_r4b.zip; written to a temp file and renamed (atomic)."""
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
