"""Fast DeLong test for two correlated AUCs (DeLong et al. 1988; Sun & Xu 2014 midrank algorithm), own code."""

import numpy as np
from scipy.stats import norm, rankdata


def _structural(y: np.ndarray, s: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    r_all = rankdata(np.concatenate([pos, neg]))
    r_pos, r_neg = rankdata(pos), rankdata(neg)
    auc = (r_all[:m].sum() - m * (m + 1) / 2) / (m * n)
    v10 = (r_all[:m] - r_pos) / n  # placement of each positive among the negatives
    v01 = 1 - (r_all[m:] - r_neg) / m  # placement of each negative among the positives
    return auc, v10, v01


def delong_test(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> tuple[float, float]:
    """(z, two-sided p) for H0: AUC(s1) = AUC(s2) on the same binary labels ``y``."""
    y = np.asarray(y).astype(int)
    a1, v10a, v01a = _structural(y, np.asarray(s1, float))
    a2, v10b, v01b = _structural(y, np.asarray(s2, float))
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    m, n = len(v10a), len(v01a)
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    if a1 == a2:
        return 0.0, 1.0
    if var <= 0:
        return float(np.sign(a1 - a2) * np.inf), 0.0
    z = (a1 - a2) / np.sqrt(var)
    return float(z), float(2 * norm.sf(abs(z)))
