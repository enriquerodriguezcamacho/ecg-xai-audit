"""Check that the outputs of each area exist and satisfy their acceptance rules; exit 1 on any FAIL.

Areas: data (M2), xai, xai_eval, global (M7-M9), final (M14). Later milestones register more areas in ``AREAS``.
"""

import argparse
import json
import sys
from collections.abc import Callable

import numpy as np

from ecgxai.data import REPO_ROOT

Check = tuple[str, bool, str]
EXPECTED_SUPERCLASS = {"NORM": 9514, "MI": 5469, "STTC": 5235, "CD": 4898, "HYP": 2649}  # Wagner et al. 2020


def check_data() -> list[Check]:
    from ecgxai.data.cache import PROCESSED, load_meta, load_segments, load_signals
    from ecgxai.data.normalization import Normalizer, ids_sha256
    from ecgxai.data.probes import PROBE_PATH, probe_sha256
    from ecgxai.data.segments import WAVES
    from ecgxai.data.splits import make_splits

    out: list[Check] = []
    meta = load_meta()
    sig = load_signals()
    out.append(
        (
            "signals shape/dtype",
            sig.shape == (len(meta), 12, 1000) and sig.dtype == np.float32,
            f"{sig.shape} {sig.dtype}",
        )
    )
    finite = all(np.isfinite(sig[k : k + 2048]).all() for k in range(0, len(sig), 2048))
    out.append(("signals finite", finite, ""))
    counts = {c: int(meta[f"y_{c}"].sum()) for c in EXPECTED_SUPERCLASS}
    out.append(("superclass counts before drop", counts == EXPECTED_SUPERCLASS, json.dumps(counts)))
    n_drop = int((~meta["has_superclass"]).sum())
    out.append(("dropped (no superclass) logged", True, f"{n_drop} records"))
    splits = make_splits(meta)
    pats = {k: set(meta.loc[v, "patient_id"]) for k, v in splits.items()}
    disjoint = all(not (pats[a] & pats[b]) for a in pats for b in pats if a < b)
    out.append(("splits patient-disjoint", disjoint, json.dumps({k: len(v) for k, v in splits.items()})))
    norm = Normalizer.load(PROCESSED / "normalizer.json")
    out.append(("normaliser fitted on train ids", norm.fitted_on == ids_sha256(splits["train"]), norm.fitted_on[:16]))
    s = load_segments()
    out.append(("segments partition every sample", bool((s["seg"].sum(axis=1) == 1).all()), ""))
    qrs = s["seg"][:, WAVES.index("QRS")][:, None]
    out.append(("sub-windows inside QRS", not bool((s["sub"] & ~qrs).any()), ""))
    fb = float((s["source"] == "fallback").mean())
    beats = int(meta["n_beats"].sum())
    fb_beats = int(meta["n_fallback_beats"].sum())
    part = int(meta["n_partial_fallback_beats"].sum())
    added = int(meta["n_detector_beats"].sum())
    detail = (
        f"records source=fallback {fb:.4f}; beats {beats}: core fallback {fb_beats}, partial (P or T) {part}, "
        f"detector-added edge {added}, any fallback window {(fb_beats + part + added) / beats:.4f}"
    )
    out.append(("fallback rate reported", True, detail))
    fig = REPO_ROOT / "results" / "checks" / "segments.png"
    out.append(("segments.png (20 records)", fig.is_file(), str(fig.relative_to(REPO_ROOT))))
    if PROBE_PATH.is_file():
        p = json.loads(PROBE_PATH.read_text())
        ok = p.get("sha256") == probe_sha256(p)
        recorded = f"probe_ids.json sha256: {p.get('sha256')}" in (REPO_ROOT / "docs/dev/PROGRESS.md").read_text()
        out.append(
            (
                "probe_ids.json hash valid and recorded in docs/dev/PROGRESS.md",
                ok and recorded,
                str(p.get("sha256"))[:16],
            )
        )
    else:
        out.append(("probe_ids.json written", False, "missing (run scripts/make_probes.py once)"))
    return out


def check_xai() -> list[Check]:
    """Every cached explanation: finite (N, 7, T) group_time, ids = probe pairs, IG convergence recorded."""
    from ecgxai.data.probes import PROBE_PATH
    from ecgxai.xai.store import ROOT

    out: list[Check] = []
    files = sorted(ROOT.glob("*/*/*.npz"))
    out.append(("attributions cached", bool(files), f"{len(files)} files in {ROOT.relative_to(REPO_ROOT)}"))
    probes = json.loads(PROBE_PATH.read_text()) if PROBE_PATH.is_file() else {}
    for f in files:
        run, method, split = f.parts[-3], f.parts[-2], f.stem
        with np.load(f) as z:
            gt, ids = z["group_time"], z["ids"]
            ok = gt.ndim == 3 and gt.shape[1] == 7 and np.isfinite(gt).all() and len(ids) == len(gt)
            if split in probes:
                ok = ok and set(ids.tolist()) <= {i for i, _ in probes[split]}
            detail = f"n {len(ids)}"
            if method.startswith("ig_"):  # P3.6 as a pass/fail check, thresholds from configs/prereg.yaml
                from ecgxai.xai_eval.criteria import ig_rel_delta, load_prereg, p36

                pr = load_prereg()
                d = ig_rel_delta(z["extra_convergence_delta"], z["extra_abs_gap"])
                verdict = p36(d, pr)
                ok = ok and verdict == "pass"
                tol = pr["criteria"]["P3.6"]["max_rel_delta"]
                detail += f", P3.6 {verdict}: rel delta median {np.median(d):.4f}, >= {tol}: {(d >= tol).sum()}"
        out.append((f"{run}/{method}/{split}", bool(ok), detail))
    return out


def check_xai_eval() -> list[Check]:
    """M9: for the main run on probe_val, every core check produced a table or is listed as not run, the summary has
    control rows, the output is not a partial (--n) run, and P3.1-P3.3 verdicts are not blocked by open rules."""
    import json

    import pandas as pd

    out: list[Check] = []
    main = REPO_ROOT / "results" / "main_run.txt"
    if not main.is_file():
        return [("results/main_run.txt", False, "missing")]
    run = main.read_text().strip()
    d = REPO_ROOT / "results" / "xai_eval" / run / "probe_val"
    vpath = d / "verdicts.json"
    if not vpath.is_file():
        return [
            (f"xai_eval/{run}/probe_val/verdicts.json", False, "missing (make xai-eval SPLIT=probe_val SUITE=core)")
        ]
    v = json.loads(vpath.read_text())
    out.append(("full run (not --n)", not v["partial"], f"n_pairs {v['n_pairs']}"))
    core = (
        "completeness",
        "mprt",
        "label",
        "random_logit",
        "deletion",
        "insertion",
        "agreement",
        "seed",
        "arch",
        "localization",
        "complexity",
        "amplitude",
    )
    for c in core:
        has = (d / f"{c}.parquet").is_file()
        out.append((f"check {c}", has or c in v["not_run"], "table" if has else f"not run: {v['not_run'].get(c)}"))
    s = pd.read_csv(d / "summary.csv")
    ctrl = {"random", "input", "edge"} & set(s["method"])
    out.append(("controls in summary", ctrl == {"random", "input", "edge"}, ",".join(sorted(ctrl))))
    blocked = [m for m, x in v["verdicts"].items() if "undecided rule" in json.dumps(x)]
    out.append(("no verdict blocked by an open rule", not blocked, ",".join(blocked)))
    return out


def check_global() -> list[Check]:
    """M8: lead_ranking.json (full rank_val, 8 independent leads), per-run outputs for the main run, status file."""
    import json

    from ecgxai.leads import INDEPENDENT

    out: list[Check] = []
    g = REPO_ROOT / "results" / "global"
    r = g / "lead_ranking.json"
    if r.is_file():
        d = json.loads(r.read_text())
        ok = sorted(d["ranking"]) == sorted(INDEPENDENT) and not d["partial"] and d["split"] == "rank_val"
        out.append(("lead_ranking.json", ok, f"{d['ig_baseline']}: {d['ranking']} (n {d['n']})"))
    else:
        out.append(("lead_ranking.json", False, "missing (make global)"))
    main = REPO_ROOT / "results" / "main_run.txt"
    run = main.read_text().strip() if main.is_file() else None
    for name in (
        "cohort_profile.npz",
        "pfi.csv",
        "wave_ablation.csv",
        "group_wave_ablation.csv",
        "sensitivity_profile.csv",
    ):
        p = g / str(run) / name
        out.append((f"global/{run}/{name}", p.is_file(), "" if p.is_file() else "missing"))
    s = g / "status.json"
    if s.is_file():
        st = json.loads(s.read_text())
        out.append(("status: full run", not st["partial"], f"not run: {sorted(st['not_run'])}"))
    else:
        out.append(("global/status.json", False, "missing"))
    return out


FINAL_FILES = (
    "model_metrics.csv",
    "lead_reduction_roar.csv",
    "lead_reduction_kar.csv",
    "fairness_reweight.csv",
    "fairness_threshold_optimizer.csv",
    "fairness_long.csv",
    "noise_aug.csv",
    "bandpass.csv",
    "conformal.csv",
    "pfi.csv",
    "wave_ablation.csv",
    "group_wave_ablation.csv",
    "reliance.json",
    "reliance.csv",
    "scorecard_inputs.json",
    "MANIFEST.json",
)


def check_final(final=None, frozen=None) -> list[Check]:
    """M14: every results/final output exists and is non-empty, MANIFEST hashes match the files, MANIFEST runs equal
    results/frozen_models.yaml."""
    import hashlib

    import yaml

    final = final or REPO_ROOT / "results" / "final"
    frozen = frozen or REPO_ROOT / "results" / "frozen_models.yaml"
    out: list[Check] = []
    for name in FINAL_FILES:
        p = final / name
        out.append((f"final/{name}", p.is_file() and p.stat().st_size > 0, "" if p.is_file() else "missing"))
    mf = final / "MANIFEST.json"
    if not mf.is_file():
        return out
    m = json.loads(mf.read_text())
    bad = [
        f
        for f, h in m["files"].items()
        if not (final / f).is_file() or hashlib.sha256((final / f).read_bytes()).hexdigest() != h
    ]
    out.append(("MANIFEST hashes match", not bad, f"{len(bad)} mismatches: {bad[:5]}"))
    runs = (yaml.safe_load(frozen.read_text()) or {}).get("runs", []) if frozen.is_file() else None
    out.append(("MANIFEST runs == frozen_models.yaml", runs == m["runs"], "" if runs == m["runs"] else "differ"))
    return out


AREAS: dict[str, Callable[[], list[Check]]] = {
    "final": check_final,
    "data": check_data,
    "xai": check_xai,
    "xai_eval": check_xai_eval,
    "global": check_global,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--area", required=True, choices=[*AREAS, "all"])
    args = ap.parse_args()
    areas = [a for a in AREAS if a != "final"] if args.area == "all" else [args.area]  # final: M14 only
    failed = 0
    for area in areas:
        for name, ok, detail in AREAS[area]():
            failed += not ok
            print(f"[{area}] {'PASS' if ok else 'FAIL'}  {name}  {detail}")
    print(f"[check_outputs] {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
