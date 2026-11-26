"""scripts/check_report_numbers.py: numbers traced with their written precision; development numbers only where
the paragraph says so; ids and references ignored."""

import importlib.util

from ecgxai.data import REPO_ROOT

_spec = importlib.util.spec_from_file_location("crn", REPO_ROOT / "scripts" / "check_report_numbers.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)


def test_matching_rules() -> None:
    pool = {0.92713, 0.45223, 0.99976, 1877.0}
    assert C.matches("0.927", pool) and C.matches("45", pool) and C.matches("0.9997", pool) and C.matches("1877", pool)
    assert not C.matches("0.931", pool) and not C.matches("0.4", pool)


def test_check_uses_dev_values_only_in_development_paragraphs() -> None:
    md = """# Results

The final AUROC is 0.927 and the gap is $-45$ % (D-033, P8.3; n = 30; k = 3).

On the development set the AUROC was 0.936.

Unexplained 0.811 here.
"""
    miss = C.check(md, final_pool={0.927, 0.45}, dev_pool={0.936, 0.811})
    assert [t for t, _ in miss] == ["0.811"]
