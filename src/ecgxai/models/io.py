"""Load a trained run from results/runs/<run_id>/ (SPEC §5 outputs) as an eval-mode model that takes mV."""

import json
from pathlib import Path

import yaml
from safetensors.torch import load_file
from torch import nn

from ecgxai.config import validate_dict
from ecgxai.data import REPO_ROOT
from ecgxai.data.normalization import Normalizer
from ecgxai.models import build_model
from ecgxai.models.wrappers import LeadSubsetModel, NormalizedModel

RUNS = REPO_ROOT / "results" / "runs"


def load_run(run_id: str, runs: Path = RUNS) -> tuple[nn.Module, list[str]]:
    """(model in eval mode taking (N, 12, T) mV, class names) of a finished run."""
    d = runs / run_id
    cfg = validate_dict(yaml.safe_load((d / "config.yaml").read_text()))
    classes = json.loads((d / "metrics_val.json").read_text())["classes"]
    kw = {} if cfg.model.arch == "resnet1d_wang" else {"kernel_size": cfg.model.kernel_size, "widen": cfg.model.widen}
    leads = cfg.leads
    inner = build_model(cfg.model.arch, n_classes=len(classes), in_leads=len(leads) if leads else 12, **kw)
    norm = Normalizer.load(d / "normalizer.json")
    model = LeadSubsetModel(inner, leads, norm) if leads else NormalizedModel(inner, norm)
    model.load_state_dict(load_file(str(d / "model.safetensors")))
    return model.eval(), classes
