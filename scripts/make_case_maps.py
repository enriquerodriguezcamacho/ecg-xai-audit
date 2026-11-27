"""Cases for the report's local-explanation figure (M15), written to results/cases/ so the figure only plots files.

uv run python scripts/make_case_maps.py --split <fold-10 probe split name>

1. Local case, selected by a fixed rule: among the probe records listed for MI in results/probe_ids.json, the one with
   the highest MI probability of R1 seed 0 (stored frozen-evaluation logits, results/final/preds) among those the model
   calls MI at its val_a F1-optimal threshold. Its maps are read from the existing attribution store; nothing is
   recomputed. -> results/cases/local_case.json
2. Second local case (D-052): the MI probe record missed at the val_a threshold with the highest MI
   probability (else the called one with the lowest); stored maps only. -> results/cases/local_case_fn.json
3. Artefact case: the first CD record of the same probe list (probe order), with and without the R9 spike, explained
   with IG-low-pass for the CD logit by the rho = 0.9 seed-0 model (a frozen run; check_split_allowed refuses others).
   -> results/cases/r9_spike_case.npz
Needs the unlock flag and results/final (it reads the frozen predictions).
"""

import argparse
import json

import numpy as np
import torch
import yaml

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta, load_segments, load_signals, rows_of
from ecgxai.eval.metrics import choose_thresholds
from ecgxai.models.io import load_run
from ecgxai.utils import seed_everything
from ecgxai.xai.context import build_context, train_stats
from ecgxai.xai.registry import EXPLAINERS, check_split_allowed
from ecgxai.xai_eval.reliance import artefact_versions

RES = REPO_ROOT / "results"
R1 = "resnet1d_wang_superdiag_s0_597f401"
R9 = "resnet1d_wang_superdiag_artifact_rho0.9_s0_597f401"
OUT = RES / "cases"
CASE_METHODS = ("ig_lowpass", "saliency", "occlusion", "gradcam1d", "edge")


def select_local_case(probe: list, ids: np.ndarray, p: np.ndarray, thr: np.ndarray, k: int, label: str) -> int:
    """ecg_id of the probe record listed for ``label`` with the highest p[:, k] among those with p[:, k] >= thr[k].

    Parameters
    ----------
    probe : [[ecg_id, class], ...] probe list.
    ids : (N,) ecg_ids aligned with ``p`` (N, C) probabilities.
    thr : (C,) val_a thresholds; ``k`` the class column.
    """
    listed = {int(i) for i, c in probe if c == label}
    pos = {int(i): float(p[j, k]) for j, i in enumerate(ids) if int(i) in listed and p[j, k] >= thr[k]}
    if not pos:
        raise SystemExit(f"no {label} probe record is predicted {label}")
    return max(pos, key=lambda i: (pos[i], -i))


def select_fn_case(
    probe: list, ids: np.ndarray, p: np.ndarray, thr: np.ndarray, k: int, label: str
) -> tuple[int, bool]:
    """D-052: (ecg_id, missed) of the ``label`` probe record the model misses (p < thr) with the highest p[:, k];
    if none is missed, the called one with the lowest p[:, k] (missed = False)."""
    listed = {int(i): float(p[j, k]) for j, i in enumerate(ids) if int(i) in {int(a) for a, c in probe if c == label}}
    missed = {i: v for i, v in listed.items() if v < thr[k]}
    if missed:
        return max(missed, key=lambda i: (missed[i], -i)), True
    return min(listed, key=lambda i: (listed[i], i)), False


def case_shares(ecg_id: int, split: str, meta, segs, methods=CASE_METHODS) -> dict:
    """Share of |A| per lead group and per wave of the record's stored map, for each method (shares sum to 1)."""
    from ecgxai.data.segments import WAVES
    from ecgxai.leads import GROUPS

    seg = np.asarray(segs["seg"][int(meta.loc[ecg_id, "row"])], np.float64)
    out = {}
    for m in methods:
        z = np.load(RES / "xai" / R1 / m / f"{split}.npz", allow_pickle=True)
        a = np.abs(np.asarray(z["group_time"][int(np.flatnonzero(z["ids"] == ecg_id)[0])], np.float64))
        tot = a.sum()
        out[m] = {
            "group": dict(zip(GROUPS, (a.sum(1) / tot).round(4).tolist(), strict=True)),
            "wave": dict(zip(WAVES, ((a @ seg.T).sum(0) / tot).round(4).tolist(), strict=True)),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    a = ap.parse_args()
    if not (RES / "final" / "MANIFEST.json").is_file():
        raise SystemExit("needs results/final (frozen predictions)")
    seed_everything(0)
    probe = json.loads((RES / "probe_ids.json").read_text())[a.split]
    meta, sig, segs = load_meta(), load_signals(), load_segments()

    z = np.load(RES / "final" / "preds" / f"{R1}.npz")
    classes = [str(c) for c in z["classes"]]
    za = np.load(RES / "runs" / R1 / "preds_val_a.npz")
    thr = choose_thresholds(za["y"], 1 / (1 + np.exp(-za["logits"])), ids=za["ids"])
    p = 1 / (1 + np.exp(-z["logits"]))
    k = classes.index("MI")
    case = select_local_case(probe, z["ids"], p, thr, k, "MI")
    j = int(np.flatnonzero(z["ids"] == case)[0])
    OUT.mkdir(parents=True, exist_ok=True)
    local = {
        "rule": "MI probe record with the highest R1 s0 MI probability among those predicted MI at the val_a threshold",
        "split": a.split,
        "run": R1,
        "ecg_id": case,
        "class": "MI",
        "p_MI": float(p[j, k]),
        "threshold_MI": float(thr[k]),
        "probabilities": dict(zip(classes, map(float, p[j]), strict=True)),
        "predicted": [c for c, q, t in zip(classes, p[j], thr, strict=True) if q >= t],
    }
    local["shares_of_abs_attribution"] = case_shares(case, a.split, meta, segs)
    (OUT / "local_case.json").write_text(json.dumps(local, indent=1) + "\n")
    fn, missed = select_fn_case(probe, z["ids"], p, thr, k, "MI")
    jf = int(np.flatnonzero(z["ids"] == fn)[0])
    fn_case = {
        "rule": "D-052: MI probe record missed at the val_a threshold with the highest MI probability (else the "
        "called MI record with the lowest probability)",
        "split": a.split,
        "run": R1,
        "ecg_id": fn,
        "missed": missed,
        "p_MI": float(p[jf, k]),
        "threshold_MI": float(thr[k]),
        "probabilities": dict(zip(classes, map(float, p[jf]), strict=True)),
        "predicted": [c for c, q, t in zip(classes, p[jf], thr, strict=True) if q >= t],
        "shares_of_abs_attribution": case_shares(fn, a.split, meta, segs),
    }
    (OUT / "local_case_fn.json").write_text(json.dumps(fn_case, indent=1) + "\n")
    print(
        f"[cases] second case ecg_id {fn}: p(MI) {fn_case['p_MI']:.3f} (missed {missed}), "
        f"predicted {fn_case['predicted']}"
    )
    print(f"[cases] local case ecg_id {case}: p(MI) {local['p_MI']:.3f}, predicted {local['predicted']}")

    check_split_allowed(R9, a.split)
    cfg = yaml.safe_load((RES / "runs" / R9 / "config.yaml").read_text())["artifact"]
    model, cl9 = load_run(R9)
    cd = cl9.index(cfg["target"])
    rid = next(int(i) for i, c in probe if c == "CD")
    ids = np.array([rid])
    rows = rows_of(meta, ids)
    x = np.asarray(sig[rows], dtype=np.float32)
    xa, mask = artefact_versions(
        x, [segs["rpeaks"][r] for r in rows], cfg["amp_mv"], cfg["electrode"], cfg["offset_ms"]
    )
    stats = train_stats()
    out = {}
    for name, xi in (("clean", x), ("spike", xa)):
        xt = torch.from_numpy(xi)
        ctx = build_context(ids, rows, model, stats, segs["rpeaks"], 0)
        e = EXPLAINERS["ig_lowpass"](model, xt, torch.tensor([cd]), ctx)
        with torch.no_grad():
            out[f"logit_{name}"] = float(model(xt)[0, cd])
        out[f"group_time_{name}"] = e.group_time[0].detach().cpu().numpy()
        out[f"x_{name}"] = xi[0]
    np.savez(OUT / "r9_spike_case.npz", ecg_id=rid, run=R9, mask=mask[0], seg=segs["seg"][rows[0]], **out)
    (OUT / "r9_spike_case.json").write_text(
        json.dumps({"ecg_id": rid, "run": R9, "logit_clean": out["logit_clean"], "logit_spike": out["logit_spike"]},
                   indent=1) + "\n"
    )  # fmt: skip
    print(f"[cases] spike case ecg_id {rid}: CD logit {out['logit_clean']:.2f} -> {out['logit_spike']:.2f}")


if __name__ == "__main__":
    main()
