"""Early-stopping rule (SPEC §6): patience 8 counted from epoch 12, improvement >= min_delta."""

from ecgxai.train.loop import should_stop


def _run(aucs: list[float], min_delta: float = 0.001, start: int = 12, patience: int = 8) -> int | None:
    best, last = float("-inf"), 0
    for epoch, auc in enumerate(aucs, 1):
        if auc >= best + min_delta:
            best, last = auc, epoch
        if should_stop(epoch, last, start, patience):
            return epoch
    return None


def test_plateau_after_epoch_9_stops_at_19() -> None:
    aucs = [0.80 + 0.01 * e for e in range(1, 10)] + [0.89] * 21
    assert _run(aucs) == 19  # epochs 12-19 are the 8 counted epochs


def test_improvement_at_15_moves_stop_to_23() -> None:
    aucs = [0.80 + 0.01 * e for e in range(1, 10)] + [0.89] * 5 + [0.90] + [0.90] * 15
    assert _run(aucs) == 23


def test_gain_below_min_delta_does_not_reset() -> None:
    aucs = [0.80 + 0.01 * e for e in range(1, 10)] + [0.89] * 5 + [0.8905] + [0.8905] * 15
    assert _run(aucs) == 19
    exact = [0.80 + 0.01 * e for e in range(1, 10)] + [0.89] * 5 + [0.891] + [0.891] * 15
    assert _run(exact) == 23  # an improvement of exactly min_delta counts (>=)


def test_never_before_start_epoch() -> None:
    assert _run([0.9] * 11) is None
