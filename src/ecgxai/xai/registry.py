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


def method_params(name: str) -> dict:
    """Parameters a method ran with (stored in the attribution meta, SPEC §8.4); values come from the modules."""
    from ecgxai.xai import ig_baselines as ig
    from ecgxai.xai import occlusion as occ
    from ecgxai.xai import smoothgrad as sg
    from ecgxai.xai.context import BEAT_LEN, BEAT_OFFSET, N_TEMPLATE_RECORDS, NOISE_FRAC

    if name == "saliency":
        return {"abs": False, "target": "logit"}
    if name == "ixg":
        return {"target": "logit"}
    if name.startswith("ig_"):
        p = {
            "baseline": name[3:],
            "method": "gausslegendre",
            "n_steps": ig.N_STEPS,
            "n_steps_retry": ig.N_STEPS_RETRY,
            "retry_if_rel_delta_above": ig.DELTA_TOL,
            "internal_batch": ig.INTERNAL_BATCH,
            "target": "logit",
        }
        if name == "ig_lowpass":
            p |= {"lowpass_hz": ig.LOWPASS_HZ, "butterworth_order": ig.LOWPASS_ORDER, "zero_phase": True}
        if name == "ig_normbeat":
            p |= {"template_offset": BEAT_OFFSET, "template_len": BEAT_LEN, "template_records": N_TEMPLATE_RECORDS}
        return p
    if name == "smoothgrad":
        return {
            "n_samples": sg.N_SAMPLES,
            "noise": "electrode-level Gaussian",
            "lead1_noise_std": f"{NOISE_FRAC} x median train lead-I std",
            "seeding": "per (seed, ecg_id)",
            "target": "logit",
        }
    if name == "occlusion":
        return {"window": occ.WINDOW, "stride": occ.STRIDE, "replacement": "interp", "unit": "lead group"}
    if name == "gradcam1d":
        return {"layer": "last_conv_block", "upsampling": "linear", "target": "logit"}
    if name in ("random", "input", "edge"):
        return {"control": name}
    raise ValueError(f"no parameters recorded for {name!r}")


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


UNLOCK_FLAG = REPO_ROOT / "results" / "FINAL_EVAL_UNLOCKED"
LABEL_READING_CHECKS = frozenset({"random_logit"})  # draw c' among the record's negative classes (D-038)


def check_label_checks_allowed(split: str, checks: set[str], flag: Path = UNLOCK_FLAG) -> None:
    """D-038: checks that read labels run on probe_test* only after the human unlock (the flag file exists)."""
    if split.startswith("probe_test") and checks & LABEL_READING_CHECKS and not flag.is_file():
        raise PermissionError(
            f"{sorted(checks & LABEL_READING_CHECKS)} read fold-10 labels on {split}: only after the unlock (D-038)"
        )


def check_split_allowed(run_id: str, split: str, frozen: Path = FROZEN) -> None:
    """XAI on probe_test* only for run_ids listed in results/frozen_models.yaml (CLAUDE.md, M14)."""
    if not split.startswith("probe_test"):
        return
    runs = (yaml.safe_load(frozen.read_text()) or {}).get("runs", []) if frozen.is_file() else []
    if run_id not in runs:
        raise PermissionError(f"{split} is allowed only for frozen run_ids ({frozen}); {run_id} is not frozen")
