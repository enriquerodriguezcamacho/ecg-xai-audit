"""Grep-based leakage guards (SPEC §2.6): evaluation datasets never augment; fold 10 and val_b are read only where the
rules allow it."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = [p for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py")]

# files allowed to name the test split: the split maker, the probe builder (label-based selection, SPEC §2.4),
# the output checker (sizes only) and the frozen final evaluation (M14)
TEST_SPLIT_ALLOWED = {
    "src/ecgxai/data/splits.py",
    "src/ecgxai/data/probes.py",
    "scripts/check_outputs.py",
    "scripts/final_eval.py",
}
# val_b: written by the training loop (logits only), read only by the conformal intervention (SPEC §2.4)
VAL_B_ALLOWED = {
    "src/ecgxai/data/splits.py",
    "src/ecgxai/train/loop.py",
    "scripts/check_outputs.py",
    "src/ecgxai/interventions/calibration_conformal.py",
    "scripts/check_runs.py",
}


def _rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def test_no_fold10_metrics_outside_final_eval() -> None:
    pattern = re.compile(r"""["']test["']\]|TEST_FOLD|strat_fold["']\]\s*==\s*10""")
    offenders = [
        _rel(p)
        for p in CODE
        if pattern.search(p.read_text())
        and _rel(p) not in TEST_SPLIT_ALLOWED
        and _rel(p) != "src/ecgxai/data/artifact.py"
    ]  # artifact.py only refuses fold 10
    assert not offenders, offenders


def test_val_b_usage() -> None:
    offenders = [_rel(p) for p in CODE if "val_b" in p.read_text() and _rel(p) not in VAL_B_ALLOWED]
    assert not offenders, offenders


def test_no_augment_eval() -> None:
    """Every ECGDataset built for evaluation passes augment=None; the only augmented one is marked TRAIN-ONLY."""
    call = re.compile(r"ECGDataset\((?P<args>[^)]*)\)", re.S)
    for p in CODE:
        text = p.read_text()
        for m in call.finditer(text):
            args = m.group("args")
            if "augment=" not in args:
                continue
            line = text[: m.start()].count("\n")
            context = "\n".join(text.splitlines()[max(0, line - 2) : line + 1])
            if re.search(r"augment=None\b", args):
                continue
            assert "TRAIN-ONLY" in context + args, f"{_rel(p)}:{line + 1} augments a dataset not marked TRAIN-ONLY"
