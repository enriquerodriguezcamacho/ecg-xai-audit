"""Mechanical report close: template round trip, missing keys, development tags, refusal before results/final."""

import importlib.util
import json

import pytest

from ecgxai.data import REPO_ROOT

_spec = importlib.util.spec_from_file_location("report_fill", REPO_ROOT / "scripts" / "report_fill.py")
RF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RF)


def test_template_is_complete_for_both_value_sets() -> None:
    """The template drove the mechanical close; the final report was then rewritten by hand (M15), so the check is
    that every key has a development and a fold-10 value, not that the template equals report/main.md."""
    tpl = (REPO_ROOT / "report" / "main.template.md").read_text()
    keys = {k for k, _ in RF.SPECS}
    for name in ("values_dev.json", "values_final.json"):
        f = REPO_ROOT / "report" / name
        if f.is_file():
            vals = json.loads(f.read_text())
            assert keys <= set(vals), name
            assert "MISSING" not in RF.render(tpl, vals), name


def test_build_requires_each_context_exactly_once(monkeypatch) -> None:
    monkeypatch.setattr(RF, "SPECS", [("a", "AUROC «0.9» on")])
    t, v = RF.build("x AUROC 0.9 on y")
    assert t == "x AUROC {{a}} on y" and v == {"a": "0.9"}
    with pytest.raises(SystemExit, match="found 2 times"):
        RF.build("AUROC 0.9 on, AUROC 0.9 on")
    with pytest.raises(SystemExit, match="found 0 times"):
        RF.build("nothing here")


def test_missing_keys_are_visible_and_dev_tags_are_stripped() -> None:
    assert RF.render("v {{k}} w {{z}}", {"k": "1"}) == "v 1 w **[MISSING z]**"
    md = "AUROC 0.9 [DEV] and V5 (0.12) [DEV, one seed]; recall [DEV, in-sample]."
    assert RF.strip_dev_tags(md) == "AUROC 0.9 and V5 (0.12) [one seed]; recall [in-sample]."


def test_formatting_helpers() -> None:
    assert RF.m(0.0034) == "$+0.003$" and RF.m(0.0017, plus=False) == "$0.002$" and RF.m(-0.0248) == "$-0.025$"
    assert RF.pct(0.27) == "27 %" and RF.pct(-0.11) == "$-11$ %" and RF.pct(0.23, True) == "$+23$ %"
    assert RF.rng([0.154, 0.205]) == "0.15-0.20" and RF.rng([0.5, 0.5]) == "0.50"


def test_final_mode_refuses_before_the_frozen_evaluation(tmp_path) -> None:
    with pytest.raises(SystemExit, match="MANIFEST"):
        RF.Final(tmp_path)


def test_p41x_and_p3n_helpers(tmp_path) -> None:
    import pandas as pd

    pd.DataFrame(
        {"method": RF.LOW_SENS + RF.HIGH_SENS, "ratio_to_input": [2.0, 2.3, 3.1, 2.7, 2.3, 4.7, 6.2, 7.5]}
    ).to_csv(tmp_path / "p41_vs_input.csv", index=False)
    assert RF.p41x(tmp_path, RF.LOW_SENS) == "2.0-3.1" and RF.p41x(tmp_path, RF.HIGH_SENS) == "4.7-7.5"
    summ = pd.DataFrame(
        [
            {"check": "P3.1_deletion", "method": "edge", "strategy": st, "n": 121, "n_nan": 4}
            for st in ("zero", "infill")
        ]
    )
    assert RF.p3n(summ) == "valid of all: zero 121/125, infill 121/125"
