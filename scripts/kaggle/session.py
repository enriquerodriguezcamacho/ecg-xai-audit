"""One Kaggle GPU session (D-020): verify code and cache, pick torch, benchmark, run the queue.

Started by the thin kernel launcher (scripts/kaggle/package.py kernel), which extracts code.tar.gz to /tmp/code and
runs this file there with --config <json>. Layout inside the session:
  /tmp/code                     code (git archive of the K commit; never part of the kernel output)
  /tmp/code/data/...            symlinks to the cache dataset (verified against configs/kaggle/cache_manifest.sha256)
  /tmp/code/results -> /kaggle/working/results   runs, env.json, benchmark.json, queue_status.json (kernel output)
  /tmp/code/logs    -> /kaggle/working/logs
Any failed check writes /kaggle/working/results/ABORT.txt and exits non-zero before training starts.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

CODE = Path("/tmp/code")
WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
TORCH_PIN_DIR = Path("/tmp/torch_pin")
DEPS_DIR = Path("/tmp/deps")
# import name -> pip name for modules the image may lack
PIP_NAME = {"yaml": "pyyaml", "sklearn": "scikit-learn", "safetensors": "safetensors", "pyarrow": "pyarrow"}
TORCH_TEST = (
    "import torch, torch.nn as nn; assert torch.cuda.is_available(); "
    "m = nn.Sequential(nn.Conv1d(12, 8, 5), nn.BatchNorm1d(8), nn.ReLU(), nn.AdaptiveAvgPool1d(1)).cuda(); "
    "x = torch.randn(4, 12, 250, device='cuda'); m(x).sum().backward(); torch.cuda.synchronize(); "
    "print(torch.__version__, torch.version.cuda)"
)


def abort(msg: str) -> None:
    (WORK / "results").mkdir(parents=True, exist_ok=True)
    (WORK / "results" / "ABORT.txt").write_text(msg + "\n")
    print(f"[session] ABORT: {msg}", flush=True)
    sys.exit(2)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_input(name: str) -> Path:
    hits = sorted(INPUT.rglob(name))
    if len(hits) != 1:
        abort(f"expected exactly one {name} under {INPUT}, found {[str(h) for h in hits]}")
    return hits[0]


def verify_and_link_cache() -> dict:
    """Check every manifest entry by sha256 (cache dataset is flat: files by basename) and symlink it into CODE."""
    manifest = (CODE / "configs" / "kaggle" / "cache_manifest.sha256").read_text().split("\n")
    out = {}
    for line in filter(None, manifest):
        want, rel = line.split()
        src = find_input(Path(rel).name)
        got = sha256(src)
        if got != want:
            abort(f"cache file {rel}: sha256 {got} != manifest {want}")
        dst = CODE / "data" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src)
        out[rel] = got
    return out


def run(cmd: list[str], env: dict | None = None, timeout: int | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout, cwd=CODE)


def pythonpath(torch_pin: bool) -> str:
    parts = ([str(TORCH_PIN_DIR)] if torch_pin else []) + [str(CODE / "src"), str(DEPS_DIR)]
    return os.pathsep.join(parts)


def choose_torch(pin: str, indices: list[str]) -> dict:
    """Install torch==pin (CUDA wheels) into TORCH_PIN_DIR and test it; fall back to the image's torch."""
    image = run([sys.executable, "-c", TORCH_TEST])
    info = {"image_torch_test": (image.stdout or image.stderr).strip()[-500:], "attempts": []}
    for url in indices:
        r = run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--quiet",
                "--target",
                str(TORCH_PIN_DIR),
                f"torch=={pin}",
                "--index-url",
                url,
            ],
            timeout=1800,
        )
        if r.returncode != 0:
            info["attempts"].append({"index": url, "install": "failed", "err": r.stderr.strip()[-300:]})
            continue
        t = run([sys.executable, "-c", TORCH_TEST], env=dict(os.environ, PYTHONPATH=str(TORCH_PIN_DIR)))
        info["attempts"].append({"index": url, "install": "ok", "torch_test": (t.stdout or t.stderr).strip()[-300:]})
        if t.returncode == 0:
            return info | {"torch_choice": "pinned", "torch_index": url}
        break  # installed but unusable with this driver: do not try other builds of the same version
    if image.returncode != 0:
        abort(f"neither torch=={pin} nor the image torch passes the CUDA test: {info}")
    return info | {"torch_choice": "image"}


def install_missing(torch_pin: bool, lock: dict[str, str]) -> list[str]:
    """Install modules missing for `import ecgxai.train.loop` at the uv.lock version into DEPS_DIR.

    ``--no-deps``: DEPS_DIR precedes the image's site-packages on PYTHONPATH, so a transitive numpy or torch pulled
    in here would shadow the image's builds; each missing module is resolved on its own instead."""
    installed = []
    for _ in range(12):
        env = dict(os.environ, PYTHONPATH=pythonpath(torch_pin))
        r = run([sys.executable, "-c", "import ecgxai.train.loop"], env=env)
        if r.returncode == 0:
            return installed
        m = re.search(r"No module named '([^'.]+)", r.stderr)
        if not m:
            abort(f"import ecgxai.train.loop failed: {r.stderr[-800:]}")
        pip = PIP_NAME.get(m.group(1), m.group(1))
        spec = f"{pip}=={lock[pip.lower()]}" if pip.lower() in lock else pip
        pip_cmd = [sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", str(DEPS_DIR), spec]
        p = run(pip_cmd, timeout=900)
        if p.returncode != 0:
            abort(f"pip install {spec} failed: {p.stderr[-500:]}")
        installed.append(spec)
    abort("too many missing modules")
    return installed


def lock_versions() -> dict[str, str]:
    out = {}
    for line in (CODE / "requirements-lock.txt").read_text().splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)", line)
        if m:
            out[m.group(1).lower()] = m.group(2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="session JSON (written by package.py kernel)")
    cfg = json.loads(ap.parse_args().config)
    for d in ("results", "logs"):
        (WORK / d).mkdir(parents=True, exist_ok=True)
        if not (CODE / d).exists():
            (CODE / d).symlink_to(WORK / d)
    code_sha = (CODE / "CODE_SHA").read_text().strip()
    if code_sha != cfg["sha"]:
        abort(f"CODE_SHA {code_sha} != session sha {cfg['sha']}")
    env_info = {"session": cfg["name"], "sha": code_sha, "cache_sha256": verify_and_link_cache()}
    print("[session] code and cache verified", flush=True)
    smi = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    env_info["gpus"] = smi.stdout.strip().splitlines()
    env_info |= choose_torch(cfg["torch_pin"], cfg["torch_indices"])
    pinned = env_info["torch_choice"] == "pinned"
    lock = lock_versions()
    env_info["deps_installed"] = install_missing(pinned, lock)
    env = dict(os.environ, PYTHONPATH=pythonpath(pinned), ECGXAI_GIT_SHA=code_sha)
    probe = (
        "import json, numpy, pandas, scipy, sklearn, torch; print(json.dumps({'python': __import__('sys').version, "
        "'torch': torch.__version__, 'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(), "
        "'n_gpus': torch.cuda.device_count(), 'numpy': numpy.__version__, 'pandas': pandas.__version__, "
        "'scipy': scipy.__version__, 'sklearn': sklearn.__version__}))"
    )
    versions = json.loads(run([sys.executable, "-c", probe], env=env).stdout)
    env_info["versions"] = versions
    env_info["lock_mismatches"] = {
        k: {"lock": lock.get(k), "used": v}
        for k, v in {
            "numpy": versions["numpy"],
            "pandas": versions["pandas"],
            "scipy": versions["scipy"],
            "scikit-learn": versions["sklearn"],
            "torch": versions["torch"].split("+")[0],
        }.items()
        if lock.get(k) != v
    }
    (WORK / "results" / "env.json").write_text(json.dumps(env_info, indent=1) + "\n")
    print(f"[session] env: {json.dumps(versions)}", flush=True)
    if cfg.get("benchmark"):
        b = run(
            [
                sys.executable,
                "scripts/time_batches.py",
                "--base",
                "configs/train/resnet1d_wang_superdiag.yaml",
                "--batches",
                "30",
                "--device",
                "cuda",
                "--variants",
                "resnet1d_wang_superdiag,xresnet1d50_superdiag",
            ],
            env=env,
        )
        (WORK / "results" / "benchmark.txt").write_text(b.stdout + b.stderr)
        print(b.stdout, flush=True)
    gpus = ",".join(str(i) for i in range(max(1, versions["n_gpus"])))
    q = subprocess.run(
        [
            sys.executable,
            "scripts/kaggle/run_queue.py",
            "--queue",
            cfg["queue"],
            "--sha",
            code_sha,
            "--runs-root",
            "results/runs",
            "--budget-hours",
            str(cfg["budget_hours"]),
            "--gpus",
            gpus,
            "--logs",
            "logs",
        ],
        env=env,
        cwd=CODE,
    )
    sys.exit(q.returncode)


if __name__ == "__main__":
    main()
