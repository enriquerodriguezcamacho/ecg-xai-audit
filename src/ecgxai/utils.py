"""Shared utilities: seeding and deterministic execution (SPEC §6)."""

import os
import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch, and switch on deterministic algorithms.

    Parameters
    ----------
    seed : int
        Seed applied to ``random``, ``numpy`` and ``torch`` (CPU and all CUDA devices).

    Notes
    -----
    Sets ``CUBLAS_WORKSPACE_CONFIG=:4096:8``, ``torch.use_deterministic_algorithms(True)`` and
    ``cudnn.benchmark = False`` as required by SPEC §6.
    """
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 (seed the legacy global RNG used by third-party code)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(device: str) -> torch.device:
    """ "cpu" | "cuda" -> torch.device; refuses "cuda" when CUDA is not available (no silent CPU fallback)."""
    if device not in ("cpu", "cuda"):
        raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' but CUDA is not available")
    return torch.device(device)


def runtime_info(device: str) -> dict:
    """Environment recorded next to every XAI / evaluation output: git sha, torch, CUDA, cuDNN, GPU, device."""
    import subprocess

    from ecgxai.data import REPO_ROOT

    env_sha = os.environ.get("ECGXAI_GIT_SHA")
    sha = (
        env_sha
        or subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REPO_ROOT
        ).stdout.strip()
    )
    info = {
        "git_sha": sha,
        "device": device,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    }
    if device == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    return info
