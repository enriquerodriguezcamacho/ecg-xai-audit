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
