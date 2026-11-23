"""Build data/processed/ (SPEC §2.3) and the segment check figure results/checks/segments.png."""

import argparse
import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ecgxai.data import REPO_ROOT  # noqa: E402
from ecgxai.data.cache import (  # noqa: E402
    META,
    NORMALIZER,
    PROCESSED,
    SEGMENTS,
    SIGNALS,
    build_cache,
    load_meta,
    load_segments,
    load_signals,
)
from ecgxai.data.segments import WAVES  # noqa: E402
from ecgxai.data.splits import make_splits  # noqa: E402
from ecgxai.leads import LEADS  # noqa: E402
from ecgxai.viz.style import OKABE_ITO, apply  # noqa: E402

FIG = REPO_ROOT / "results" / "checks" / "segments.png"
N_PLOT = 20
SEED = 0
FS = 100
WAVE_COLOURS = dict(zip(WAVES, OKABE_ITO[: len(WAVES)], strict=True))  # TP drawn unshaded


def plot_segments(out=FIG, n: int = N_PLOT, seed: int = SEED) -> None:
    """Lead II of ``n`` random train records with the six waves shaded (from data/processed only)."""
    apply()
    meta = load_meta()
    sig = load_signals()
    seg = load_segments()
    ids = np.sort(np.random.default_rng(seed).choice(make_splits(meta)["train"], size=n, replace=False))
    t = np.arange(sig.shape[-1]) / FS
    fig, axes = plt.subplots(n // 2, 2, figsize=(11, 1.1 * n // 2), sharex=True)
    for ax, ecg_id in zip(axes.ravel(), ids, strict=True):
        r = int(meta.loc[ecg_id, "row"])
        for w, wave in enumerate(WAVES):
            if wave == "TP":
                continue
            ax.fill_between(
                t,
                0,
                1,
                where=seg["seg"][r, w],
                color=WAVE_COLOURS[wave],
                alpha=0.3,
                lw=0,
                transform=ax.get_xaxis_transform(),
                label=wave,
            )
        ax.plot(t, sig[r, LEADS.index("II")], color="black", lw=0.6)
        ax.set_title(f"ecg_id {ecg_id} (lead II, source {seg['source'][r]})", loc="left", pad=2)
        ax.set_ylabel("mV")
    for ax in axes[-1]:
        ax.set_xlabel("s")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, title="wave (TP unshaded)")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, required=False, default=4, help="processes for reading raw files")
    ap.add_argument("--plot-only", action="store_true", help="only redraw segments.png from an existing cache")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[make_cache] %(message)s")
    complete = all((PROCESSED / n).exists() for n in (SIGNALS, META, SEGMENTS, NORMALIZER))
    if args.plot_only or complete:
        if complete and not args.plot_only:
            print(f"[make_cache] cache complete in {PROCESSED.relative_to(REPO_ROOT)}; not rebuilt")
    else:
        summary = build_cache(out_dir=PROCESSED, workers=args.workers)
        print(json.dumps(summary, indent=1))
    plot_segments()
    print(f"[make_cache] wrote {FIG.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
