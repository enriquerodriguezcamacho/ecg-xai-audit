"""Every number in the report's Results, Actions and Insights and Discussion must come from a written output (M15).

uv run python scripts/check_report_numbers.py [--report report/main.md]

Numbers are matched with the precision they are written with (0.927 matches any source value that rounds to 0.927; a
percentage 45 % matches a source fraction 0.45; signs are ignored, a minus written as "$-0.004$" included). Sources:
- final: results/final (csv / json), results/tables/*_final.csv, the fold-10 probe-set batteries (summary.csv,
  p41_vs_input.csv) and the exploratory post-hoc tables (results/posthoc);
- development, accepted only in a sentence that says "development" or refers to the development probe set, val_a,
  R4 / R4b training or the CPU-vs-GPU check: results/tables/*_dev.csv, the development batteries, results/repro,
  results/runs/*/metrics_val.json, results/interventions/*/table_val_dev.csv;
- the pre-registration (configs/prereg.yaml) for thresholds.
Ignored: decision ids (D-0xx), criterion ids (P8.3), section references, k values, sample sizes written as n = ..,
years, the seeds 0-4 and small integers used as counts in words. Prints every number it could not trace and exits 1
if there is any, so the remaining ones are checked by hand.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ecgxai.data import REPO_ROOT

RES = REPO_ROOT / "results"
R1 = "resnet1d_wang_superdiag_s0_597f401"
NUM = re.compile(r"(?<![\w.§-])-?\$?-?(\d+(?:\.\d+)?)")
DEV_HINT = re.compile(r"develop|val_a|R4b?\b|train macro AUROC|CPU and GPU|D-042|125-record", re.I)
SKIP = re.compile(
    r"D-0\d\d|P\d\.\d|§\s*\d+|k = \d|\$?n = [\d\\, ]+|\[@|\\(?:cref|label)\{[^}]*\}|F\d_|R\d s\d|seeds? \d-\d|s\d\b"
)


def _walk(obj, out: set) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _walk(v, out)
    elif isinstance(obj, list | tuple):
        for v in obj:
            _walk(v, out)
    elif isinstance(obj, int | float) and not isinstance(obj, bool) and np.isfinite(obj):
        out.add(float(obj))


def values_from(paths) -> set:
    vals: set = set()
    for p in paths:
        p = Path(p)
        try:
            if p.suffix == ".csv":
                df = pd.read_csv(p)
                for c in df.columns:
                    _walk(pd.to_numeric(df[c], errors="coerce").dropna().tolist(), vals)
            elif p.suffix == ".json":
                _walk(json.loads(p.read_text()), vals)
            elif p.suffix in (".yaml", ".yml"):
                _walk(yaml.safe_load(p.read_text()), vals)
        except (ValueError, OSError):
            continue
    return vals


def final_sources(res: Path = RES) -> list[Path]:
    return [
        *(res / "final").glob("*.csv"),
        *(res / "final").glob("*.json"),
        *(res / "tables").glob("*_final.csv"),
        *(res / "xai_eval_m14").rglob("summary.csv"),
        *(res / "xai_eval_m14_r4b").rglob("summary.csv"),
        *(res / "xai_eval_m14_post").rglob("summary.csv"),
        *(res / "xai_eval_m14").rglob("p41_vs_input.csv"),
        *(res / "posthoc").glob("*.csv"),
        *(res / "overfit").glob("*.csv"),
        *(res / "cases").glob("*.json"),
        *(res / "xai_eval_m14").rglob("verdicts.json"),
        REPO_ROOT / "configs" / "prereg.yaml",
    ]


def dev_sources(res: Path = RES) -> list[Path]:
    return [
        *(res / "tables").glob("*_dev.csv"),
        *(res / "xai_eval").rglob("summary.csv"),
        *(res / "xai_eval_r4b").rglob("summary.csv"),
        *(res / "xai_eval_v2").rglob("summary.csv"),
        *(res / "xai_eval_v2").rglob("p41_vs_input.csv"),
        *(res / "repro").glob("*.csv"),
        *(res / "repro").glob("*.json"),
        *(res / "runs").glob("*/metrics_val.json"),
        *(res / "interventions").glob("*/table_val_dev.csv"),
        *(res / "posthoc").glob("*probe_val*.csv"),
    ]


def matches(token: str, pool: set) -> bool:
    x = float(token)
    d = len(token.split(".")[1]) if "." in token else 0
    for v in pool:
        for cand in (abs(v), abs(100 * v)):
            # rounded, or truncated ("at least 0.9997" for 0.99976)
            if round(cand, d) == x or (d == 0 and round(cand) == x) or (d >= 3 and np.floor(cand * 10**d) / 10**d == x):
                return True
    return False


def sentences(md: str) -> list[str]:
    """Paragraphs and table cells of Results onwards."""
    body = md[md.index("# Results") :]
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    body = re.sub(r"(?<=\d)[ \u2009](?=\d{3}\b)", "", body)  # thousands separators (2 158 -> 2158)
    body = re.sub(r"\\,", "", body)
    out = []
    for para in re.split(r"\n\s*\n", body):  # paragraphs: development hints apply to the whole paragraph
        out += [c for c in para.replace("\n", " ").split("|") if c.strip()]  # table rows split into cells
    return out


def check(md: str, final_pool: set, dev_pool: set) -> list[tuple[str, str]]:
    missing = []
    for sent in sentences(md):
        text = SKIP.sub(" ", sent)
        pool = final_pool | (dev_pool if DEV_HINT.search(sent) else set())
        for tok in NUM.findall(text):
            if "." not in tok and int(tok) < 13:  # small integers: counts of methods, seeds, classes, leads
                continue
            if "." not in tok and 1900 < int(tok) < 2100:
                continue
            if not matches(tok, pool):
                missing.append((tok, sent.strip()[:160]))
    return missing


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", type=Path, default=REPO_ROOT / "report" / "main.md")
    a = ap.parse_args()
    miss = check(a.report.read_text(), values_from(final_sources()), values_from(dev_sources()))
    for tok, sent in miss:
        print(f"[numbers] NOT TRACED {tok!r}: {sent}")
    print(f"[numbers] {len(miss)} numbers not traced to a written output")
    raise SystemExit(1 if miss else 0)


if __name__ == "__main__":
    main()
