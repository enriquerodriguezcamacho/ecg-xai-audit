# ecg-xai-audit — Kaggle session 1, plan C (D-027): paste this whole file as ONE cell of an interactive notebook.
# Inputs attached in the editor: datasets ecgxai-code-597f401 and ecgxai-ptbxl-cache; accelerator GPU; internet ON.
# Same as the batch session: code sha 597f401, cache sha256 manifest check (abort on mismatch), torch choice, the
# resumable runner on every visible GPU (budget 10 h). /kaggle/working/results_s1.zip is rebuilt (atomically) after the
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
    "name": "s1-interactive",
    "sha": "597f401",
    "queue": "configs/train/grid/queues/kaggle_s1.txt",
    "budget_hours": 10.0,
    "benchmark": True,
    "torch_pin": "2.15.0",
    "torch_indices": [f"https://download.pytorch.org/whl/{c}" for c in ("cu130", "cu129", "cu128", "cu126")],
}
WORK = Path(os.environ.get("ECGXAI_KAGGLE_WORK", "/kaggle/working"))
INPUT = Path(os.environ.get("ECGXAI_KAGGLE_INPUT", "/kaggle/input"))
CODE = Path(os.environ.get("ECGXAI_KAGGLE_CODE", "/tmp/code"))  # session.py itself expects /tmp/code
ZIP = WORK / "results_s1.zip"
ZIP_TRIGGERS = ("[session] env:", "[queue] done", "[queue] FAILED", "[queue] budget", "[queue] finished", "ABORT")


def zip_results() -> None:
    """results/ and logs/ of the working dir into results_s1.zip; written to a temp file and renamed (atomic)."""
    tmp = ZIP.parent / (ZIP.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for d in ("results", "logs"):
            for p in sorted((WORK / d).rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(WORK).as_posix())
    os.replace(tmp, ZIP)
    runs = sorted(p.parent.name for p in (WORK / "results" / "runs").glob("*/metrics_val.json"))
    print(f"[cell] {ZIP} updated ({ZIP.stat().st_size / 1e6:.1f} MB; finished runs: {runs})", flush=True)


def main() -> None:
    tars = glob.glob(str(INPUT / "**" / "code.tar.gz"), recursive=True)
    assert len(tars) == 1, f"attach exactly one code dataset (ecgxai-code-597f401); found {tars}"
    if CODE.exists():  # a re-run in the same session: rebuild code + cache links, keep /kaggle/working
        shutil.rmtree(CODE)
    with tarfile.open(tars[0]) as t:
        t.extractall(CODE.parent, filter="data")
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
