"""configs/prereg.yaml and configs/clinical_masks.yaml are exact machine copies of the frozen documents (M9).

test_prereg_matches_doc: same criterion IDs as docs/PREREGISTRATION.md, each `doc` field equals its table row
verbatim, and every numeric threshold in the YAML appears in that row (or its section heading; "x %" counts as x/100,
"a-b" integer ranges are expanded, "half" counts as 0.5). P0 numbers are checked against the P0 section.
test_clinical_masks_match_doc: the YAML equals the "Machine copy" block of docs/CLINICAL_MASKS.md, text and content.
"""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
PREREG_DOC = ROOT / "docs" / "PREREGISTRATION.md"
MASKS_DOC = ROOT / "docs" / "CLINICAL_MASKS.md"
PREREG_YAML = ROOT / "configs" / "prereg.yaml"
MASKS_YAML = ROOT / "configs" / "clinical_masks.yaml"

_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def _doc_rows(text: str) -> dict[str, tuple[str, str]]:
    """criterion ID -> (verbatim table row, section heading)."""
    rows, heading = {}, ""
    for line in text.splitlines():
        if line.startswith("## "):
            heading = line
        m = re.match(r"^\| (P\d\.\d) \| .* \|$", line)
        if m:
            rows[m.group(1)] = (line, heading)
    return rows


def _numbers(text: str) -> set[float]:
    out: set[float] = set()
    for m in re.finditer(r"(\d+)-(\d+)(?![\d.])", text):
        a, b = int(m.group(1)), int(m.group(2))
        if a < b <= a + 20:
            out.update(float(i) for i in range(a, b + 1))
    for t in _NUM.findall(text):
        v = abs(float(t))
        out.update({v, v / 100})
    if re.search(r"\bhalf\b", text):
        out.add(0.5)
    return out


def _leaves(v) -> list[float]:
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return []
    if isinstance(v, (int, float)):
        return [float(v)]
    if isinstance(v, list):
        return [x for e in v for x in _leaves(e)]
    if isinstance(v, dict):
        return [x for e in v.values() for x in _leaves(e)]
    return []


def check_prereg(yaml_path: Path, doc_path: Path = PREREG_DOC) -> None:
    """Raise AssertionError if ``yaml_path`` is not an exact machine copy of ``doc_path``."""
    doc = doc_path.read_text()
    y = yaml.safe_load(yaml_path.read_text())
    rows = _doc_rows(doc)
    assert set(y["criteria"]) == set(rows), set(y["criteria"]) ^ set(rows)
    for cid, crit in y["criteria"].items():
        row, heading = rows[cid]
        assert crit["doc"] == row, f"{cid}: doc field differs from the table row"
        allowed = _numbers(row) | _numbers(heading)
        for v in _leaves({k: val for k, val in crit.items() if k != "doc"}):
            assert any(abs(v - a) < 1e-12 for a in allowed), f"{cid}: {v} not in the document row"
    p0 = doc.split("## P0.")[1].split("\n## ")[0]
    p0_nums = _numbers(p0)
    for k in ("bootstrap_n", "bootstrap_seed", "ci_level", "alpha"):
        assert any(abs(float(y["P0"][k]) - a) < 1e-12 for a in p0_nums), k
    assert y["P0"]["resampling_unit"] in p0 and y["P0"]["multiple_testing"].capitalize() in p0


def check_masks(yaml_path: Path, doc_path: Path = MASKS_DOC) -> None:
    """Raise AssertionError if ``yaml_path`` differs from the machine-copy block of ``doc_path``."""
    block = re.search(r"```yaml\n(.*?)```", doc_path.read_text(), re.S).group(1)
    text = yaml_path.read_text()
    assert text == block
    assert yaml.safe_load(text) == yaml.safe_load(block)


@pytest.mark.skipif(not PREREG_YAML.is_file(), reason="configs/prereg.yaml not created yet")
def test_prereg_matches_doc() -> None:
    check_prereg(PREREG_YAML)


@pytest.mark.skipif(not PREREG_YAML.is_file(), reason="configs/prereg.yaml not created yet")
def test_prereg_p9_clarifications_d021() -> None:
    p9 = yaml.safe_load(PREREG_YAML.read_text())["P9"]
    assert p9["order"] == ["trustworthy", "use_with_caution", "not_trustworthy"]
    assert "P7.2 evaluated and not flagged" in p9["trustworthy"]["all_of"]
    assert "P3.3 partially or faithful" in p9["use_with_caution"]["all_of"]
    assert p9["P7.2_not_evaluable"] == {"max_label": "use_with_caution", "note_in_T2": True}
    assert p9["plausibility_upgrades_label"] is False


@pytest.mark.skipif(not MASKS_YAML.is_file(), reason="configs/clinical_masks.yaml not created yet")
def test_clinical_masks_match_doc() -> None:
    check_masks(MASKS_YAML)


def test_checker_catches_a_changed_threshold(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text(
        "## P0. Statistical conventions\n- Unit of resampling: patient. Bootstrap: 1000 resamples, seed 0, "
        "percentile 95 % CI (alpha=0.05, two-sided).\n- Multiple per-class tests: Holm correction.\n\n"
        "## P4. Robustness\n| ID | Criterion | Rule |\n|---|---|---|\n| P4.2 | Amplitude | flag if median > 0.6 [J] |\n"
    )
    base = (
        "P0: {resampling_unit: patient, bootstrap_n: 1000, bootstrap_seed: 0, ci_level: 0.95, alpha: 0.05, "
        "multiple_testing: holm}\ncriteria:\n  P4.2:\n    doc: '| P4.2 | Amplitude | flag if median > 0.6 [J] |'\n"
    )
    good, bad = tmp_path / "good.yaml", tmp_path / "bad.yaml"
    good.write_text(base + "    flag_median_above: 0.6\n")
    bad.write_text(base + "    flag_median_above: 0.65\n")
    check_prereg(good, doc)
    with pytest.raises(AssertionError):
        check_prereg(bad, doc)
