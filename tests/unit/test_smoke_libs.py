"""One tiny call per pinned library (M0 acceptance)."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn


def _tiny_net() -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Conv1d(12, 4, 5, padding=2),
        nn.ReLU(inplace=False),
        nn.Conv1d(4, 3, 5, padding=2),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
    ).eval()


def test_captum_saliency() -> None:
    from captum.attr import Saliency

    x = torch.randn(2, 12, 100, requires_grad=True)
    attr = Saliency(_tiny_net()).attribute(x, target=1)
    assert attr.shape == (2, 12, 100)


def test_zennit_epsilon_plus_flat() -> None:
    from zennit.attribution import Gradient
    from zennit.composites import EpsilonPlusFlat

    net = _tiny_net()
    x = torch.randn(2, 12, 100)
    with Gradient(model=net, composite=EpsilonPlusFlat()) as attributor:
        _, rel = attributor(x, torch.eye(3)[[1, 1]])
    assert rel.shape == (2, 12, 100)
    assert torch.isfinite(rel).all()


def test_interpret_ebm() -> None:
    from interpret.glassbox import ExplainableBoostingClassifier

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(50, 3)), columns=["a", "b", "c"])
    y = (X["a"] > 0).astype(int)
    ebm = ExplainableBoostingClassifier(interactions=0, outer_bags=2, random_state=0).fit(X, y)
    assert len(ebm.term_importances()) == 3


def test_fairlearn_metricframe() -> None:
    from fairlearn.metrics import MetricFrame
    from sklearn.metrics import recall_score

    y = np.array([0, 1, 1, 0, 1, 0])
    mf = MetricFrame(metrics=recall_score, y_true=y, y_pred=y, sensitive_features=["m", "f"] * 3)
    assert mf.by_group.shape[0] == 2


def test_mapie_multilabel_controller() -> None:
    from mapie.risk_control import MultiLabelClassificationController
    from sklearn.linear_model import LogisticRegression
    from sklearn.multioutput import MultiOutputClassifier

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    Y = (X[:, :2] > 0).astype(int)
    clf = MultiOutputClassifier(LogisticRegression()).fit(X, Y)

    def predict_proba(x: np.ndarray) -> np.ndarray:
        return np.stack([p[:, 1] for p in clf.predict_proba(x)], axis=1)

    ctrl = MultiLabelClassificationController(predict_function=predict_proba, target_level=0.9)
    assert ctrl is not None


def test_wfdb_import() -> None:
    import wfdb

    assert hasattr(wfdb, "rdsamp")


@pytest.mark.slow
def test_torchvision_import() -> None:
    import torchvision

    assert torchvision.__version__.startswith("0.29")
