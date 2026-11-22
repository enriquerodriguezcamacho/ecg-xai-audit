import numpy as np
import torch

import ecgxai
from ecgxai.utils import seed_everything


def test_version() -> None:
    assert isinstance(ecgxai.__version__, str)


def test_seed_everything_reproducible() -> None:
    seed_everything(123)
    a = (np.random.rand(3), torch.rand(3))  # noqa: NPY002
    seed_everything(123)
    b = (np.random.rand(3), torch.rand(3))  # noqa: NPY002
    np.testing.assert_array_equal(a[0], b[0])
    assert torch.equal(a[1], b[1])
    assert torch.are_deterministic_algorithms_enabled()
