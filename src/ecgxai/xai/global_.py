"""Global explanations (SPEC §8.3): cohort profiles, grouped permutation importance (Fisher et al. 2019, grouped by lead
group / independent lead), wave and group x wave ablation, glass-box agreement. All perturbations go through
``ecgxai.perturb`` / ``propagate_delta`` so every perturbed record is a physically consistent ECG."""

import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau, spearmanr
from torch import Tensor, nn

from ecgxai.data.segments import WAVES
from ecgxai.eval.metrics import per_class_auroc
from ecgxai.leads import GROUPS, INDEPENDENT, to_independent
from ecgxai.perturb import permute_u, replace_groups, replace_u

BATCH = 64
GROUP_LEADS = {"limb": ("I", "II"), **{g: (g,) for g in GROUPS[1:]}}


def cohort_profile(group_time: Tensor, seg: Tensor, signed: bool = False) -> np.ndarray:
    """(N, 7, T), (N, 6, T) -> (N, 7, 6) relative density: mass in cell / cell duration, divided by the mean |A| per
    sample of the record's map; 1 = uniform. ``signed`` uses the signed mass in the numerator only (the denominator is
    always the mean |A|, so it cannot flip sign or vanish). Waves absent from a record and records whose map is all
    zero give NaN."""
    group_time, seg = group_time.detach().cpu(), seg.cpu()  # profiles are computed from stored maps on CPU
    a_abs = group_time.double().abs()
    a = group_time.double() if signed else a_abs
    s = seg.double()
    nan = torch.tensor(float("nan"), dtype=torch.float64)
    mass = torch.einsum("ngt,nwt->ngw", a, s)
    dur = s.sum(-1)[:, None, :]  # (N, 1, 6)
    per_sample = a_abs.sum(dim=(1, 2)) / (a.shape[1] * a.shape[2])
    per_sample = per_sample.where(per_sample > 0, nan)
    dens = mass / dur.where(dur > 0, nan)
    return (dens / per_sample[:, None, None]).numpy()


@torch.no_grad()
def _scores(model: nn.Module, x: Tensor) -> np.ndarray:
    model.eval()
    return torch.cat([torch.sigmoid(model(x[k : k + BATCH])) for k in range(0, len(x), BATCH)]).cpu().numpy()


def grouped_pfi(
    model: nn.Module, x: Tensor, y: np.ndarray, unit: str, classes: list[str], n_repeats: int = 10, seed: int = 0
) -> pd.DataFrame:
    """Permute whole units (all samples of the unit's independent leads) across records; derived leads follow.

    Returns columns unit, class, delta_auroc_mean, delta_auroc_sd (base AUROC - permuted AUROC).
    """
    units = GROUP_LEADS if unit == "group" else {lead: (lead,) for lead in INDEPENDENT}
    base = per_class_auroc(y, _scores(model, x))
    rng = np.random.default_rng(seed)
    rows = []
    for name, leads in units.items():
        idx = [INDEPENDENT.index(lead) for lead in leads]
        drops = []
        for _ in range(n_repeats):
            perm = torch.from_numpy(rng.permutation(len(x))).to(x.device)
            drops.append(base - per_class_auroc(y, _scores(model, permute_u(x, idx, perm))))
        d = np.stack(drops)
        rows += [
            {"unit": name, "class": c, "delta_auroc_mean": d[:, k].mean(), "delta_auroc_sd": d[:, k].std(ddof=1)}
            for k, c in enumerate(classes)
        ]
    return pd.DataFrame(rows)


def wave_ablation_importance(
    model: nn.Module,
    x: Tensor,
    y: np.ndarray,
    seg: Tensor,
    classes: list[str],
    train_mean_mv: np.ndarray,
    strategies: tuple[str, ...] = ("interp", "mean"),
) -> pd.DataFrame:
    """Remove one wave on all independent leads; columns strategy, wave, class, delta_auroc."""
    base = per_class_auroc(y, _scores(model, x))
    mu = torch.as_tensor(train_mean_mv, dtype=x.dtype, device=x.device)
    rows = []
    for strategy in strategies:
        for w, wave in enumerate(WAVES):
            m = seg[:, w][:, None, :].expand(-1, len(INDEPENDENT), -1)
            d = base - per_class_auroc(y, _scores(model, replace_u(x, m, strategy, train_mean_mv=mu)))
            rows += [
                {"strategy": strategy, "wave": wave, "class": c, "delta_auroc": d[k]} for k, c in enumerate(classes)
            ]
    return pd.DataFrame(rows)


def group_wave_ablation(
    model: nn.Module,
    x: Tensor,
    y: np.ndarray,
    seg: Tensor,
    classes: list[str],
    train_mean_mv: np.ndarray,
    strategy: str = "interp",
) -> pd.DataFrame:
    """Remove one (group, wave) cell (42 cells); columns group, wave, class, delta_auroc."""
    base = per_class_auroc(y, _scores(model, x))
    mu = torch.as_tensor(train_mean_mv, dtype=x.dtype, device=x.device)
    rows = []
    for g, group in enumerate(GROUPS):
        for w, wave in enumerate(WAVES):
            mg = torch.zeros(len(x), len(GROUPS), x.shape[-1], dtype=torch.bool, device=x.device)
            mg[:, g] = seg[:, w]
            d = base - per_class_auroc(y, _scores(model, replace_groups(x, mg, strategy, train_mean_mv=mu)))
            rows += [{"group": group, "wave": wave, "class": c, "delta_auroc": d[k]} for k, c in enumerate(classes)]
    return pd.DataFrame(rows)


def glassbox_agreement(cnn_profile: np.ndarray, glassbox_importance: np.ndarray, top: int = 5) -> dict:
    """Agreement of two (7, 6) cell maps: Spearman, Kendall and overlap of the top-``top`` cells."""
    a, b = np.nan_to_num(cnn_profile).ravel(), np.nan_to_num(glassbox_importance).ravel()
    ta, tb = set(np.argsort(-a)[:top]), set(np.argsort(-b)[:top])
    return {
        "spearman": float(spearmanr(a, b).statistic),
        "kendall": float(kendalltau(a, b).statistic),
        f"top{top}_overlap": len(ta & tb) / top,
    }


def independent_ig_contribution(model: nn.Module, x: Tensor, targets: Tensor, baseline: Tensor) -> Tensor:
    """(N, 8, T) IG contribution in independent-lead space (SPEC §11.1: u x independent gradient, path-integrated).

    IG runs on ``IndependentInputWrapper`` (x = x0 + from_independent(u - u0)) from u_b = to_independent(baseline) to
    u = to_independent(x), so completeness holds in u space and limb credit is not split over the six limb leads."""
    from captum.attr import IntegratedGradients

    from ecgxai.models.wrappers import IndependentInputWrapper
    from ecgxai.xai.ig_baselines import INTERNAL_BATCH, N_STEPS

    model.eval()
    w = IndependentInputWrapper(model, x)
    a = IntegratedGradients(w, multiply_by_inputs=True).attribute(
        to_independent(x),
        baselines=to_independent(baseline),
        target=targets,
        n_steps=N_STEPS,
        method="gausslegendre",
        internal_batch_size=INTERNAL_BATCH,
    )
    return a.detach()


def lead_scores(model: nn.Module, x: Tensor, n_classes: int, baseline: Tensor, batch: int = BATCH) -> np.ndarray:
    """(N, C, 8) sum over time of abs(independent-space IG contribution) per record, class and independent lead."""
    out = np.zeros((len(x), n_classes, len(INDEPENDENT)))
    for c in range(n_classes):
        for k in range(0, len(x), batch):
            xb, bb = x[k : k + batch], baseline[k : k + batch]
            t = torch.full((len(xb),), c, dtype=torch.long, device=x.device)
            out[k : k + batch, c] = independent_ig_contribution(model, xb, t, bb).abs().sum(-1).cpu().numpy()
    return out


def rank_leads(scores: np.ndarray) -> list[str]:
    """Independent leads by decreasing mean of ``scores`` (N, C, 8) over records and classes (ties keep INDEPENDENT
    order)."""
    mean = np.nanmean(scores, axis=(0, 1))
    return [INDEPENDENT[i] for i in np.argsort(-mean, kind="stable")]
