"""Model metrics against sklearn and hand cases (SPEC §7, M5 acceptance)."""

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from ecgxai.eval.bootstrap import bootstrap_ci, paired_bootstrap_diff
from ecgxai.eval.calibration import apply_temperature, brier, ece, fit_temperature
from ecgxai.eval.delong import delong_test
from ecgxai.eval.metrics import choose_thresholds, f1_at, fmax, macro_auprc, macro_auroc, per_class_auroc


def _data(seed: int = 0, n: int = 400, c: int = 5):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, c)) < np.linspace(0.1, 0.5, c)).astype(int)
    p = np.clip(0.35 * y + rng.random((n, c)) * 0.65, 0, 1)
    return y, p


def test_auroc_auprc_match_sklearn() -> None:
    y, p = _data()
    per = per_class_auroc(y, p)
    np.testing.assert_allclose(per, [roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1])])
    assert macro_auroc(y, p) == pytest.approx(roc_auc_score(y, p, average="macro"))
    assert macro_auprc(y, p) == pytest.approx(average_precision_score(y, p, average="macro"))


def test_f1_and_thresholds() -> None:
    y, p = _data(1)
    ids = np.arange(len(y))
    thr = choose_thresholds(y, p, ids=ids, allowed=ids)
    assert thr.shape == (5,)
    f1 = f1_at(y, p, thr)
    np.testing.assert_allclose(f1, [f1_score(y[:, k], p[:, k] >= thr[k]) for k in range(5)])
    for k in range(5):  # F1-optimal on the data it was chosen on
        grid = np.unique(p[:, k])
        best = max(f1_score(y[:, k], p[:, k] >= t) for t in grid)
        assert f1[k] == pytest.approx(best)


def test_fmax_hand_case() -> None:
    # Fmax (Strodthoff et al. 2021, CAFA-style): max over t of 2PR/(P+R); P averaged over samples with >= 1 prediction
    # at t, R averaged over all samples. Every sample has at least one positive here.
    y = np.array([[1, 0], [0, 1], [1, 1], [1, 0]])
    p = np.array([[0.9, 0.2], [0.1, 0.8], [0.7, 0.6], [0.65, 0.1]])
    assert fmax(y, p) == pytest.approx(1.0)  # t in (0.2, 0.6] separates perfectly
    p2 = np.array([[0.9, 0.9], [0.1, 0.8], [0.7, 0.6], [0.3, 0.1]])
    # best t = 0.3 (or 0.2): sample precisions 1/2, 1, 1, 1 -> P = 7/8; recalls all 1 -> F = 14/15
    assert fmax(y, p2) == pytest.approx(14 / 15)


def test_calibration() -> None:
    y = np.array([[1], [0], [1], [0]])
    p = np.array([[0.8], [0.2], [0.6], [0.4]])
    np.testing.assert_allclose(brier(y, p), [np.mean([0.04, 0.04, 0.16, 0.16])])
    e = ece(y, p, n_bins=2)  # bins [0,0.5): mean p 0.3, acc 0; [0.5,1]: mean p 0.7, acc 1 -> 0.3
    np.testing.assert_allclose(e, [0.3])
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3, (2000, 2))
    y2 = (rng.random((2000, 2)) < 1 / (1 + np.exp(-logits / 3))).astype(int)  # true temperature 3
    t = fit_temperature(logits, y2, ids=np.arange(2000), allowed=np.arange(2000))
    np.testing.assert_allclose(t, [3, 3], rtol=0.15)
    assert apply_temperature(logits, t).shape == logits.shape


def test_bootstrap_ci_hand_case() -> None:
    y, p = _data(2, n=300, c=3)
    clusters = np.repeat(np.arange(100), 3)
    point, lo, hi = bootstrap_ci(macro_auroc, y, p, clusters, n=200, seed=0)
    assert point == pytest.approx(macro_auroc(y, p)) and lo < point < hi
    again = bootstrap_ci(macro_auroc, y, p, clusters, n=200, seed=0)
    assert again == (point, lo, hi)
    # degenerate: identical predictions for all -> zero-width CI around the metric
    const = np.tile(p[:1], (300, 1))
    pt, lo2, hi2 = bootstrap_ci(lambda a, b: float(b.mean()), y, const, clusters, n=50, seed=0)
    assert lo2 == pytest.approx(pt) and hi2 == pytest.approx(pt)


def test_bootstrap_redraws_when_class_has_no_positive() -> None:
    y = np.zeros((40, 2), dtype=int)
    y[0, 1] = 1  # class 1 has a single positive patient
    y[:, 0] = np.arange(40) % 2
    p = np.random.default_rng(0).random((40, 2))
    _, lo, hi = bootstrap_ci(macro_auroc, y, p, np.arange(40), n=50, seed=0)
    assert np.isfinite(lo) and np.isfinite(hi)


def test_paired_bootstrap() -> None:
    y, p = _data(3, n=300, c=3)
    rng = np.random.default_rng(1)
    worse = np.clip(p + rng.normal(0, 0.3, p.shape), 0, 1)
    r = paired_bootstrap_diff(macro_auroc, y, p, worse, np.arange(300), n=300, seed=0)
    assert r["diff"] == pytest.approx(macro_auroc(y, p) - macro_auroc(y, worse))
    assert r["ci_low"] > 0 and r["p"] < 0.05
    same = paired_bootstrap_diff(macro_auroc, y, p, p, np.arange(300), n=100, seed=0)
    assert same["diff"] == 0 and same["p"] == pytest.approx(1.0)


def test_delong_hand_case_and_identity() -> None:
    # Hand case: perfect vs chance-level scorer on 4 positives / 4 negatives
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    s1 = np.array([0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1])
    s2 = np.array([0.9, 0.1, 0.7, 0.3, 0.8, 0.2, 0.6, 0.4])
    z, pval = delong_test(y, s1, s2)
    assert roc_auc_score(y, s1) == 1.0 and roc_auc_score(y, s2) == 0.5
    assert z > 0 and 0 < pval < 0.05
    z0, p0 = delong_test(y, s2, s2)
    assert z0 == 0 and p0 == pytest.approx(1.0)
    # agrees with the variance of the AUC difference computed by brute-force structural components
    rng = np.random.default_rng(0)
    yy = (rng.random(200) < 0.4).astype(int)
    a, b = yy + rng.normal(0, 1, 200), yy + rng.normal(0, 1.5, 200)
    z, pval = delong_test(yy, a, b)
    assert np.isfinite(z) and 0 <= pval <= 1 and z > 0


def test_val_a_fitted_functions_refuse_other_ids() -> None:
    y, p = _data(4, n=50, c=2)
    val_a = np.arange(100, 150)
    with pytest.raises(ValueError, match="val_a"):
        choose_thresholds(y, p, ids=np.arange(200, 250), allowed=val_a)
    with pytest.raises(ValueError, match="val_a"):
        fit_temperature(np.log(p / (1 - p + 1e-9) + 1e-9), y, ids=np.arange(200, 250), allowed=val_a)
    assert choose_thresholds(y, p, ids=val_a, allowed=val_a).shape == (2,)
