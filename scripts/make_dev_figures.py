"""Render F2-F7 from the XAI store and battery outputs (development, probe_val / probe_val_sub).

uv run python scripts/make_dev_figures.py --store results/xai_cpu --eval <battery dir> --tag cpu   (provisional)
uv run python scripts/make_dev_figures.py --official                                               (GPU store)

Provisional mode writes results/figures_dev/<tag>/ with a "provisional" note (never the report). --official writes
results/figures/ (development probe_val, official GPU store; fold-10 versions in M14) and refuses unless the
battery was computed on cuda (D-035: official XAI = DGX GPU). A figure whose
inputs do not exist yet is skipped and listed.
"""

import argparse
from pathlib import Path

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta, load_segments, load_signals
from ecgxai.viz import figures_xai as F

R2 = "resnet1d_wang_subdiag_s0_597f401"
COURSE = ["saliency", "ixg", "ig_zero", "ig_lowpass", "ig_normbeat", "smoothgrad", "occlusion", "gradcam1d"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    run = (REPO_ROOT / "results" / "main_run.txt").read_text().strip()
    ap.add_argument("--store", type=Path, default=REPO_ROOT / "results" / "xai")
    ap.add_argument("--eval", type=Path, default=REPO_ROOT / "results" / "xai_eval" / run / "probe_val")
    ap.add_argument("--seed-eval", type=Path, default=None, help="battery dir with the R1 s0-s4 seed check (Q1)")
    ap.add_argument("--global-dir", type=Path, default=REPO_ROOT / "results" / "global" / run)
    ap.add_argument("--global-method", default=None, help="method for F3 (default: the D-030 IG winner)")
    ap.add_argument("--tag", default="cpu")
    ap.add_argument("--official", action="store_true")
    ap.add_argument(
        "--final",
        metavar="SPLIT",
        default=None,
        help="M14: F2, F4-F7 from the fold-10 probe-set battery results/xai_eval_m14/<run>/<SPLIT> (its subclass set "
        "is <SPLIT>_sub) -> results/figures_final",
    )
    a = ap.parse_args()
    sub_split = "probe_val_sub"
    if a.final:
        a.eval = REPO_ROOT / "results" / "xai_eval_m14" / run / a.final
        a.official, sub_split, a.global_dir = True, a.final + "_sub", Path("/nonexistent")  # global: dev only (F3)
    meta = F.battery_meta(a.eval)
    if a.official:
        if (meta.get("runtime") or {}).get("device") != "cuda" or meta.get("partial"):
            raise SystemExit("--official needs the full GPU battery (runtime.device == cuda, not partial; D-035)")
        out, note = REPO_ROOT / "results" / "figures", "development (probe_val), official GPU store"
        if a.final:
            out, note = REPO_ROOT / "results" / "figures_final", "fold-10 probe set (frozen run_ids, M14)"
    else:
        out = REPO_ROOT / "results" / "figures_dev" / a.tag
        note = f"PROVISIONAL ({a.tag} store, development probe_val) - not for the report"
    done, skipped = [], []
    try:
        F.fig_f2(a.store, R2, sub_split, COURSE, load_signals(), load_meta(), load_segments(), out, note)
        done.append("F2")
    except FileNotFoundError as e:
        skipped.append(f"F2 ({e.filename})")
    gm = a.global_method
    if gm is None:
        sel = a.eval / "ig_baseline_selection.json"
        gm = __import__("json").loads(sel.read_text())["main"]["winner"] if sel.is_file() else None
    if gm and (a.global_dir / "cohort_profile.npz").is_file():
        F.fig_f3(a.global_dir, gm, out, note)
        done.append("F3")
    else:
        skipped.append("F3 (global outputs / IG selection missing)")
    for fid, fn, need in (
        ("F4", F.fig_f4, "mprt.parquet"),
        ("F5", F.fig_f5, "deletion.parquet"),
        ("F7", F.fig_f7, "localization.parquet"),
    ):
        if (a.eval / need).is_file():
            fn(a.eval, out, note)
            done.append(fid)
        else:
            skipped.append(f"{fid} ({need} missing)")
    if (a.eval / "agreement.parquet").is_file():
        F.fig_f6(a.eval, out, note, seed_dir=a.seed_eval)
        done.append("F6")
    else:
        skipped.append("F6 (agreement.parquet missing)")
    print(f"[figures] {out}: rendered {done}; skipped {skipped}")


if __name__ == "__main__":
    main()
