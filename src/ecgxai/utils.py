"""Shared utilities: seeding and deterministic execution (SPEC §6)."""

import os
import random

import numpy as np
import torch


def disable_tf32() -> None:
    """Keep every CUDA convolution and matmul in full fp32 (no TF32).

    cuDNN allows TF32 by default on Ampere and later (H200 on the DGX); it changed gradient maps by up to 6e-2
    relative to CPU fp32, outside the D-035 tolerances. The models were trained in fp32 (T4, no TF32).
    """
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


disable_tf32()  # on import: every script and test that uses ecgxai runs CUDA in fp32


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
    disable_tf32()


def resolve_device(device: str) -> torch.device:
    """ "cpu" | "cuda" -> torch.device; refuses "cuda" when CUDA is not available (no silent CPU fallback).

    For "cuda" it also switches on the SPEC §6 deterministic flags (CUBLAS workspace, deterministic algorithms,
    cuDNN deterministic, no benchmark); TF32 is always off (``disable_tf32``).
    """
    if device not in ("cpu", "cuda"):
        raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' but CUDA is not available")
    disable_tf32()
    if device == "cuda":
        # SPEC §6 deterministic flags for the XAI / evaluation scripts (training gets them from seed_everything):
        # without them CUDA backward passes are not bit-reproducible run to run (~1e-10 on the maps), which breaks
        # the D-035 cut-and-resume identity check. Must run before cuBLAS is initialised (before any model.to).
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        # warn_only: AdaptiveMaxPool1d (concat pooling, output size 1) has no flagged-deterministic CUDA backward;
        # with output size 1 the windows do not overlap, so its scatter never collides (bit-identical maps measured
        # on resnet1d_wang and xresnet1d50 checkpoints, DGX 2026-11-24).
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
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
