"""End-to-end smoke of scripts/run_xai_eval.py checks + aggregation on a tiny model with in-memory maps (no data)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from ecgxai.data.normalization import Normalizer
from ecgxai.data.segments import SUBWINDOWS, WAVES
from ecgxai.leads import from_independent
from ecgxai.models import build_model
from ecgxai.models.wrappers import NormalizedModel
from ecgxai.xai.base import XAIContext
from ecgxai.xai.registry import EXPLAINERS
from ecgxai.xai_eval import criteria as C

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import run_xai_eval as R  # noqa: E402

T, N = 100, 4
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


class FakeBattery:
    """Duck-typed Battery: same attributes the checks use, built from a tiny untrained model."""

    def __init__(self, methods: list[str]) -> None:
        torch.manual_seed(0)
        norm = Normalizer(mu=np.zeros(12), sigma=np.ones(12) * 0.2, fitted_on="toy")
        self.model = NormalizedModel(build_model("resnet1d_wang", n_classes=5), norm).eval()
        self.classes, self.methods, self.split, self.run = CLASSES, methods, "probe_val", "toy"
        g = torch.Generator().manual_seed(1)
        self.x = from_independent(torch.randn(N, 8, T, generator=g) * 0.3)
        self.ids = np.arange(100, 100 + N)
        self.targets = np.array([0, 1, 2, 3])
        self.patients = np.array([1, 1, 2, 3])
        self.cls_names = np.array([CLASSES[t] for t in self.targets])
        seg = torch.zeros(N, len(WAVES), T, dtype=torch.bool)
        for w, (a, b) in zip(WAVES, ((0, 10), (10, 20), (20, 30), (30, 40), (40, 60), (60, T)), strict=True):
            seg[:, WAVES.index(w), a:b] = True
        self.seg, self.sub = seg, torch.zeros(N, len(SUBWINDOWS), T, dtype=torch.bool)
        self.meta = pd.DataFrame({f"y_{c}": [i == j for i in range(N)] for j, c in enumerate(CLASSES)}, index=self.ids)
        t = torch.from_numpy(self.targets)
        e = {m: EXPLAINERS[m](self.model, self.x, t, self.ctx()) for m in methods}
        self.maps = {m: e[m].group_time for m in methods}
        self.kind = {m: e[m].kind for m in methods}
        self.extra = {m: {k: np.asarray(v) for k, v in e[m].extra.items()} for m in methods}

    def ctx(self) -> XAIContext:
        return XAIContext(self.ids, np.zeros(12), 0.01, np.zeros((8, 65)), 25, [np.array([25, 75])] * N)

    def temporal(self, m: str) -> bool:
        return self.kind[m] == "temporal"

    frame = R.Battery.frame


@pytest.mark.slow
def test_core_checks_and_aggregation(monkeypatch) -> None:
    b = FakeBattery(["saliency", "ig_zero", "gradcam1d", "random", "input"])
    args = SimpleNamespace(shuffled_run=None, seed_runs=None, arch_run=None, sub_run=None, n=None)
    only = {
        "completeness",
        "mprt",
        "random_logit",
        "deletion",
        "insertion",
        "agreement",
        "complexity",
        "amplitude",
        "label",
        "seed",
        "arch",
        "localization",
    }
    monkeypatch.setattr(R, "CORE_STRATEGIES", ("zero", "interp"))  # keep the smoke fast
    tables, not_run = R.run_checks(b, only, args)
    assert set(not_run) == {"label", "seed", "arch", "localization"}  # missing inputs are recorded, not skipped
    assert set(tables["completeness"]["method"]) == {"ig_zero"}
    for name in ("mprt", "random_logit", "deletion", "insertion", "complexity", "amplitude"):
        assert set(tables[name]["method"]) == set(b.methods), name
    assert set(tables["agreement"].query("temporal")["level"]) == {"time"}  # Grad-CAM only at the temporal marginal

    pr = C.load_prereg()
    summary, verdicts = R.aggregate(tables, pr)
    assert {"median", "iqr", "skewness", "kurtosis", "median_ci_low", "worst_class"} <= set(summary.columns)
    assert verdicts["ig_zero"]["P3.6"] in ("pass", "fail", "inconclusive")
    assert "undecided rule" in str(verdicts["saliency"]["P3.1"])  # P31_AUC_STAT not decided: fails closed
    monkeypatch.setattr(C, "P31_AUC_STAT", "mean")
    monkeypatch.setattr(C, "P31_MODES", "both")
    monkeypatch.setattr(C, "P21_CONFLICT", "inconclusive")
    summary, verdicts = R.aggregate(tables, pr)
    assert verdicts["saliency"]["P3.3"] in ("faithful", "partially", "not faithful", "inconclusive")
    assert set(verdicts["saliency"]["P3.1"]) == {"zero", "interp"}
    assert verdicts["saliency"]["P2.1"] in ("pass", "fail", "inconclusive")
    assert "_P5.1" in verdicts and verdicts["_P5.1"]["verdict"] in ("supported", "not supported")
