"""Normalizer: per-lead z-score fitted only on the given ids (SPEC §2.3, §2.5, leakage checklist §2.6)."""

import hashlib

import numpy as np
import pytest
import torch

from ecgxai.data.normalization import Normalizer, fit_normalizer, ids_sha256


def _toy(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(loc=np.arange(12)[None, :, None], scale=1 + np.arange(12)[None, :, None], size=(40, 12, 100))
    return x.astype(np.float32), np.arange(1000, 1040)


def test_fit_matches_per_lead_moments() -> None:
    x, ids = _toy()
    n = fit_normalizer(x, ids)
    x64 = x.astype(np.float64)
    np.testing.assert_allclose(n.mu, x64.mean(axis=(0, 2)), rtol=1e-10)
    np.testing.assert_allclose(n.sigma, x64.std(axis=(0, 2)), rtol=1e-10)
    assert n.mu.shape == (12,) and n.sigma.shape == (12,)


def test_hash_is_sha256_of_sorted_ids() -> None:
    x, ids = _toy()
    n = fit_normalizer(x, ids)
    expected = hashlib.sha256(np.sort(ids).astype(np.int64).tobytes()).hexdigest()
    assert n.fitted_on == expected == ids_sha256(ids[::-1])


def test_normalizer_fit_only_on_train() -> None:
    """Rows not passed to fit_normalizer cannot influence it: val rows with huge values leave mu unchanged."""
    x, ids = _toy()
    train_rows = np.arange(30)
    x_val_poisoned = x.copy()
    x_val_poisoned[30:] += 1e6
    a = fit_normalizer(x[train_rows], ids[train_rows])
    b = fit_normalizer(x_val_poisoned[train_rows], ids[train_rows])
    np.testing.assert_array_equal(a.mu, b.mu)
    assert a.fitted_on == ids_sha256(ids[:30]) != ids_sha256(ids)


def test_rejects_mismatched_ids() -> None:
    x, ids = _toy()
    with pytest.raises(ValueError):
        fit_normalizer(x, ids[:-1])
    with pytest.raises(ValueError):
        fit_normalizer(x, np.concatenate([ids[:-1], ids[:1]]))  # duplicate id


def test_apply_and_roundtrip(tmp_path) -> None:
    x, ids = _toy()
    n = fit_normalizer(x, ids)
    z = n.apply(torch.from_numpy(x))
    assert z.dtype == torch.float32 and z.shape == x.shape
    np.testing.assert_allclose(z.double().mean(dim=(0, 2)).numpy(), 0, atol=1e-5)
    np.testing.assert_allclose(z.double().std(dim=(0, 2), correction=0).numpy(), 1, atol=1e-5)
    p = tmp_path / "normalizer.json"
    n.save(p)
    m = Normalizer.load(p)
    np.testing.assert_array_equal(m.mu, n.mu)
    np.testing.assert_array_equal(m.sigma, n.sigma)
    assert m.fitted_on == n.fitted_on
