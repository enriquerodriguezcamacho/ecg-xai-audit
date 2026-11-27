"""Static leakage guards (SPEC §2.6): evaluation datasets never augment; fold 10 and val_b are read only where the
rules allow it. Regex checks are deliberately broad; the augmentation check parses calls with ``ast``."""

import ast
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
    # name probe_test* only to refuse it unless the run is frozen (M14)
    "src/ecgxai/xai/registry.py",
    "scripts/run_xai.py",
    "scripts/dgx/m14_inputs_manifest.py",  # refuses to upload any fold-10 path (D-043)
    # reads the frozen evaluation's written outputs (fold-10 probe-set batteries) to fill the report; refuses to run
    # before results/final/MANIFEST.json exists
    "scripts/report_fill.py",
    # report v2 figures: split sizes for the protocol panel and plots of written fold-10 outputs (results/final,
    # the fold-10 probe-set batteries and stores); computes no metric
    "src/ecgxai/viz/paper.py",
}
# val_b: written by the training loop (logits + labels for conformal), read only by the conformal intervention
VAL_B_ALLOWED = {
    "src/ecgxai/data/splits.py",
    "src/ecgxai/train/loop.py",
    "scripts/check_outputs.py",
    "scripts/check_runs.py",
    "src/ecgxai/interventions/calibration_conformal.py",
    "src/ecgxai/viz/paper.py",  # val_b size only, for the protocol panel of Fig. 1
}


def _rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def test_no_fold10_metrics_outside_final_eval() -> None:
    """Any reference to the test split (quoted 'test', probe_test*, TEST_FOLD, fold 10) only in allowlisted files."""
    pattern = re.compile(
        r"""["']test["']|probe_test|TEST_FOLD|strat_fold["']?\]?\s*==\s*10\b|\.strat_fold\s*==\s*10\b|isin\(\[[^\]]*\b10\b"""
    )
    allowed = TEST_SPLIT_ALLOWED | {"src/ecgxai/data/artifact.py"}  # artifact.py only refuses fold 10
    offenders = [_rel(p) for p in CODE if pattern.search(p.read_text()) and _rel(p) not in allowed]
    assert not offenders, offenders


def test_val_b_usage() -> None:
    """val_b (and indirect reads of saved predictions) only where allowed; no metric next to val_b in the writer."""
    indirect = re.compile(r"preds_val_b|preds_\{|preds_\*|preds_val_\{|preds_val_\[")
    offenders = [
        _rel(p)
        for p in CODE
        if ("val_b" in p.read_text() or indirect.search(p.read_text())) and _rel(p) not in VAL_B_ALLOWED
    ]
    assert not offenders, offenders
    metric = re.compile(r"macro_auroc|per_class_auroc|macro_auprc|fmax|f1_at|bootstrap_ci|ece\(|brier\(")
    for name in ("src/ecgxai/train/loop.py", "scripts/check_runs.py"):
        for i, line in enumerate((ROOT / name).read_text().splitlines(), 1):
            assert not ("val_b" in line and metric.search(line)), f"{name}:{i} computes a metric on val_b"


def test_no_augment_eval() -> None:
    """Every ECGDataset call passes augment=None (keyword or 4th positional), except one marked TRAIN-ONLY."""
    for p in CODE:
        text = p.read_text()
        lines = text.splitlines()
        for node in ast.walk(ast.parse(text)):
            if not (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", getattr(node.func, "attr", None)) == "ECGDataset"
            ):
                continue
            aug = next((k.value for k in node.keywords if k.arg == "augment"), None)
            if aug is None and len(node.args) >= 4:
                aug = node.args[3]
            if aug is None or (isinstance(aug, ast.Constant) and aug.value is None):
                continue
            src = "\n".join(lines[max(0, node.lineno - 3) : node.end_lineno])
            assert "TRAIN-ONLY" in src, f"{_rel(p)}:{node.lineno} augments a dataset not marked TRAIN-ONLY"
