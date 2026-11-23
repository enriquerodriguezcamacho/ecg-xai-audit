"""Report tables T1 (model performance) and T2 (explanation trust scorecard), docs/FIGURES.md.

Pure builders over already computed results; scripts/make_tables.py reads the files and writes CSV + Markdown.
Development tables are on val_a / probe_val and say so in a ``split`` column (final numbers come from M14 only).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecgxai.data.labels import SUPERCLASSES
from ecgxai.xai_eval import criteria as C

CONTROLS = ("random", "input", "edge")


def t1_rows_from_runs(run_dirs: list[Path], role: dict[str, str]) -> pd.DataFrame:
    """One row per finished run: model role, run_id, device, split, n, macro AUROC with its CI, AUPRC, Fmax and
    per-class AUROC (from metrics_val.json / run.json)."""
    rows = []
    for d in run_dirs:
        m = json.loads((d / "metrics_val.json").read_text())
        r = json.loads((d / "run.json").read_text())
        rows.append(
            {
                "model": role.get(d.name, r.get("config_name", d.name)),
                "run_id": d.name,
                "device": r.get("device", "cpu"),
                "split": m["split"],
                "n": m["n"],
                "macro_auroc": m["macro_auroc"],
                "ci_low": m["macro_auroc_ci95"][0],
                "ci_high": m["macro_auroc_ci95"][1],
                "macro_auprc": m.get("macro_auprc"),
                "fmax": m.get("fmax"),
                **{f"auroc_{c}": m["per_class_auroc"].get(c) for c in SUPERCLASSES},
            }
        )
    return pd.DataFrame(rows)


def t1(cnn: pd.DataFrame, glassbox: pd.DataFrame | None, seed_group: str = "R1") -> pd.DataFrame:
    """T1: CNN rows, a mean-over-seeds row for ``seed_group`` (P1.2), then the glass-box / trivial baselines."""
    out = [cnn]
    sel = cnn[cnn["model"].str.startswith(seed_group)]
    if len(sel) > 1:
        mean = sel.select_dtypes("number").mean()
        out.append(
            pd.DataFrame(
                [
                    {
                        "model": f"{seed_group} mean of {len(sel)} seeds",
                        "run_id": "",
                        "device": ",".join(sorted(set(sel["device"]))),
                        "split": "val_a",
                        **mean.to_dict(),
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                    }
                ]
            )
        )
    if glassbox is not None and len(glassbox):
        g = glassbox.rename(columns={"model": "model"}).copy()
        g["run_id"], g["device"] = "", "cpu"
        out.append(g[[c for c in g.columns if c in cnn.columns or c in ("model", "split", "n")]])
    return pd.concat(out, ignore_index=True)


def _fmt(v) -> str:
    if isinstance(v, dict):
        return ", ".join(f"{k}: {_fmt(x)}" for k, x in v.items())
    if isinstance(v, float):
        return f"{v:.3f}"
    return "" if v is None else str(v)


def t2(verdicts: dict, prereg: dict, methods: list[str]) -> pd.DataFrame:
    """Trust scorecard: one row per method with the P2/P3/P5/P6 verdicts, the P9 label (D-021) and its note.

    Checks not run yet are shown as "not evaluated"; controls are references and get no label (P2 text).
    """
    rows = []
    for m in methods:
        v = verdicts.get(m, {})
        p61 = v.get("P6.1", {})
        row = {
            "method": m,
            "P2.1": v.get("P2.1", "not evaluated"),
            "P2.2": v.get("P2.2", "not evaluated"),
            "P2.3": v.get("P2.3", "not evaluated"),
            "P3.1": _fmt(v.get("P3.1", "not evaluated")),
            "P3.3": v.get("P3.3", "not evaluated"),
            "P3.6": v.get("P3.6", "n/a" if not m.startswith("ig_") else "not evaluated"),
            "P4.1": v.get("P4.1", "not evaluated"),
            "P4.2_amplitude_tracking": v.get("P4.2_amplitude_tracking", "not evaluated"),
            "P5.2": v.get("P5.2", "not evaluated"),
            "P5.3_median": v.get("P5.3", np.nan),
            "P6.1_plausible": (", ".join(c for c, ok in p61.items() if ok) or "none") if p61 else "not evaluated",
            "P6.2_worst_median_coverage": v.get("P6.2_worst_median_coverage", np.nan),
            "P7.2": v.get("P7.2", "not evaluated"),
        }
        if m in CONTROLS:
            row["label"], row["note"] = "reference (control, not scored)", ""
        else:
            row["label"], row["note"] = C.p9_label(
                {k: row[k] for k in ("P2.1", "P2.2", "P3.3", "P4.1", "P7.2")} | {"P7.1_valid": v.get("P7.1_valid")},
                prereg,
            )
            if v.get("P2.1_note"):
                row["note"] = "; ".join(x for x in (row["note"], v["P2.1_note"]) if x)
            if any("undecided rule" in str(row[k]) for k in ("P2.1", "P3.1", "P3.3")):
                row["label"], row["note"] = "blocked", "a P2.1 / P3.1 rule is not decided yet (docs/decisions.md)"
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, title: str) -> str:
    """Plain Markdown table (no extra dependency), numbers to 3 decimals."""
    cols = list(df.columns)
    lines = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append(
            "| "
            + " | ".join(_fmt(r[c]) if not isinstance(r[c], float) or np.isfinite(r[c]) else "" for c in cols)
            + " |"
        )
    return "\n".join(lines) + "\n"


__all__ = ["t1_rows_from_runs", "t1", "t2", "to_markdown"]
