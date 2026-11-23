"""T1 / T2 builders on toy inputs (docs/FIGURES.md)."""

import json

import pandas as pd

from ecgxai.data.labels import SUPERCLASSES
from ecgxai.viz.tables import t1, t1_rows_from_runs, t2, to_markdown
from ecgxai.xai_eval.criteria import load_prereg


def _run(root, name, auc, device="cuda"):
    d = root / name
    d.mkdir()
    (d / "metrics_val.json").write_text(
        json.dumps(
            {
                "split": "val_a",
                "n": 1076,
                "macro_auroc": auc,
                "macro_auroc_ci95": [auc - 0.01, auc + 0.01],
                "macro_auprc": 0.8,
                "fmax": 0.8,
                "per_class_auroc": dict.fromkeys(SUPERCLASSES, auc),
            }
        )
    )
    (d / "run.json").write_text(json.dumps({"device": device, "config_name": "resnet1d_wang_superdiag"}))
    return d


def test_t1_rows_seed_mean_and_baselines(tmp_path) -> None:
    dirs = [_run(tmp_path, f"r1_s{s}_k", 0.93 + 0.01 * s) for s in range(3)]
    roles = {d.name: f"R1 s{i}" for i, d in enumerate(dirs)}
    glass = pd.DataFrame([{"model": "prevalence", "split": "val_a", "n": 1076, "macro_auroc": 0.5}])
    df = t1(t1_rows_from_runs(dirs, roles), glass)
    assert list(df["model"]) == ["R1 s0", "R1 s1", "R1 s2", "R1 mean of 3 seeds", "prevalence"]
    assert abs(df.loc[3, "macro_auroc"] - 0.94) < 1e-12
    assert "| R1 s0 |" in to_markdown(df, "T1")


def test_t2_labels_controls_and_blocked() -> None:
    pr = load_prereg()
    v = {
        "ig_zero": {"P2.1": "pass", "P2.2": "pass", "P3.3": "faithful", "P3.6": "pass", "P6.1": {"IMI": True}},
        "saliency": {"P2.1": "fail", "P2.2": "fail", "P3.3": "partially"},
        "occlusion": {"P2.1": "undecided rule: x", "P3.3": "faithful"},
        "smoothgrad": {"P2.1": "inconclusive", "P2.1_note": "conflict note", "P2.2": "pass", "P3.3": "faithful"},
    }
    df = t2(v, pr, ["ig_zero", "saliency", "occlusion", "smoothgrad", "random"]).set_index("method")
    assert df.loc["smoothgrad", "label"] == "use_with_caution" and "conflict note" in df.loc["smoothgrad", "note"]
    # P4.1 / P7.2 belong to M12: not evaluated -> D-021 caps the label at use_with_caution
    assert df.loc["ig_zero", "label"] == "use_with_caution"  # P4.1 not evaluated: not trustworthy yet
    assert df.loc["ig_zero", "P6.1_plausible"] == "IMI"
    assert df.loc["saliency", "label"] == "not_trustworthy"
    assert df.loc["occlusion", "label"] == "blocked"
    assert df.loc["random", "label"].startswith("reference")
    assert df.loc["saliency", "P3.6"] == "n/a"
