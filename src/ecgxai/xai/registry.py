"""Explainer registry and method sets (SPEC §8.1-8.2)."""

from pathlib import Path

import yaml

from ecgxai.data import REPO_ROOT
from ecgxai.xai.controls import edge_map, input_map, random_map
from ecgxai.xai.gradcam import gradcam1d
from ecgxai.xai.gradients import ixg, saliency
from ecgxai.xai.ig_baselines import make_ig
from ecgxai.xai.occlusion import occlusion
from ecgxai.xai.smoothgrad import smoothgrad

EXPLAINERS = {
    "saliency": saliency,
    "ixg": ixg,
    "ig_zero": make_ig("zero"),
    "ig_lowpass": make_ig("lowpass"),
    "ig_normbeat": make_ig("normbeat"),
    "smoothgrad": smoothgrad,
    "occlusion": occlusion,
    "gradcam1d": gradcam1d,
    "random": random_map,
    "input": input_map,
    "edge": edge_map,
}
METHOD_SETS = {
    "course": ["saliency", "ixg", "ig_zero", "ig_lowpass", "ig_normbeat", "smoothgrad", "occlusion", "gradcam1d"],
    "frontier": ["timing", "lrp_epsplus"],  # M11
    "controls": ["random", "input", "edge"],
}
FROZEN = REPO_ROOT / "results" / "frozen_models.yaml"


def resolve_methods(spec: str) -> list[str]:
    """Comma-separated method names and/or set names -> ordered unique list of registered methods."""
    out: list[str] = []
    for item in (s.strip() for s in spec.split(",") if s.strip()):
        names = METHOD_SETS.get(item, [item])
        for n in names:
            if n not in EXPLAINERS:
                raise ValueError(f"unknown or not yet implemented method {n!r}")
            if n not in out:
                out.append(n)
    return out


def check_split_allowed(run_id: str, split: str, frozen: Path = FROZEN) -> None:
    """XAI on probe_test* only for run_ids listed in results/frozen_models.yaml (CLAUDE.md, M14)."""
    if not split.startswith("probe_test"):
        return
    runs = (yaml.safe_load(frozen.read_text()) or {}).get("runs", []) if frozen.is_file() else []
    if run_id not in runs:
        raise PermissionError(f"{split} is allowed only for frozen run_ids ({frozen}); {run_id} is not frozen")
