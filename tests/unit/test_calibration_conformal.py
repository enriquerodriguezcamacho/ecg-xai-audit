"""Temperature + conformal risk control on synthetic logits (SPEC §11.4)."""

import numpy as np

from ecgxai.interventions.calibration_conformal import calibrate_and_control


def _data(n: int, seed: int):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, 3)) < 0.3).astype(int)
    logits = 3.0 * (2 * y - 1) + rng.normal(0, 2.0, (n, 3))  # over-confident scores
    return logits, y


def test_crc_reaches_target_recall_and_temperature_lowers_ece() -> None:
    la, ya = _data(2000, 0)
    lb, yb = _data(2000, 1)
    ids = np.arange(2000)
    res = calibrate_and_control(la, ya, ids, lb, yb, target_recall=0.9, allowed_a=ids)
    assert res["temperature"].shape == (3,) and (res["temperature"] > 0).all()
    assert (res["ece_after"] <= res["ece_before"] + 1e-9).sum() >= 2
    assert res["sets_a"].dtype == bool and res["sets_a"].shape == (2000, 3)
    assert np.nanmean(res["recall"]) >= 0.88  # exchangeable synthetic data: CRC holds within sampling error
    assert 0 < res["set_size"].mean() <= 3
    assert (
        res["n_calibration"] + res["n_calibration_dropped_no_label"] == 2000
        and res["n_calibration_dropped_no_label"] > 0
    )
