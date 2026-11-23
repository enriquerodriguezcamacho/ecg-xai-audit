"""Report figures (docs/FIGURES.md). Each function reads only files in data/processed or results/ and writes
report/figures/<ID>.{pdf,png} (.claude/rules/figures.md). Register new figures in ``FIGURES``."""

from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ecgxai.data import REPO_ROOT  # noqa: E402
from ecgxai.data.cache import load_meta, load_segments, load_signals  # noqa: E402
from ecgxai.data.segments import WAVES  # noqa: E402
from ecgxai.leads import GROUPS, LEADS, LIMB  # noqa: E402
from ecgxai.viz.style import OKABE_ITO, apply  # noqa: E402

OUT = REPO_ROOT / "report" / "figures"
FS = 100
F1_RECORD = 7  # first NORM-only clean train record, no core fallback, no detector-added beat (rule in PROGRESS M7)
WAVE_COLOURS = dict(zip(WAVES, OKABE_ITO[: len(WAVES)], strict=True))


def _save(fig: plt.Figure, fig_id: str) -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [OUT / f"{fig_id}.pdf", OUT / f"{fig_id}.png"]
    for p in paths:
        fig.savefig(p)
    plt.close(fig)
    return paths


def fig_f1() -> list[Path]:
    """F1: what the model sees: 12 leads (mV) of one record with ECGDeli waves shaded, the 7 lead groups, and the
    7 x 6 group x wave grid used for every comparison."""
    apply()
    meta, sig, seg = load_meta(), load_signals(), load_segments()
    r = int(meta.loc[F1_RECORD, "row"])
    x, waves = np.asarray(sig[r]), seg["seg"][r]
    t = np.arange(x.shape[-1]) / FS
    fig = plt.figure(figsize=(11, 6.2))
    ax = fig.add_axes([0.06, 0.08, 0.62, 0.84])
    step = 1.6
    for k, lead in enumerate(LEADS):
        ax.plot(t, x[k] - k * step, color="black", lw=0.6)
        ax.text(-0.15, -k * step, lead, ha="right", va="center", fontsize=8)
    for w, wave in enumerate(WAVES):
        if wave == "TP":
            continue
        ax.fill_between(
            t,
            0,
            1,
            where=waves[w],
            color=WAVE_COLOURS[wave],
            alpha=0.3,
            lw=0,
            transform=ax.get_xaxis_transform(),
            label=wave,
        )
    y_limb = (-(len(LIMB) - 1) * step - 0.5, 0.5)
    ax.annotate(
        "",
        xy=(10.25, y_limb[0]),
        xytext=(10.25, y_limb[1]),
        annotation_clip=False,
        arrowprops={"arrowstyle": "-", "lw": 1.5},
    )
    ax.text(
        10.35,
        np.mean(y_limb),
        "limb group\n(I, II measured;\nIII, aVR, aVL,\naVF derived)",
        va="center",
        fontsize=7,
    )
    for k in range(len(LIMB), len(LEADS)):
        ax.text(10.35, -k * step, f"group {LEADS[k]}", va="center", fontsize=7)
    ax.set_xlim(0, 10)
    ax.set_yticks([])
    ax.set_xlabel("time (s)")
    ax.set_title(
        f"ecg_id {F1_RECORD} (NORM, train): 12 leads in mV, 1.6 mV between traces; waves from ECGDeli", loc="left"
    )
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=5, frameon=False, fontsize=7, title="wave (TP unshaded)"
    )
    g = fig.add_axes([0.86, 0.3, 0.13, 0.45])
    g.imshow(np.zeros((len(GROUPS), len(WAVES))), cmap="Greys", vmin=0, vmax=1)
    g.set_xticks(range(len(WAVES)), WAVES, rotation=90, fontsize=7)
    g.set_yticks(range(len(GROUPS)), GROUPS, fontsize=7)
    g.set_xticks(np.arange(-0.5, len(WAVES)), minor=True)
    g.set_yticks(np.arange(-0.5, len(GROUPS)), minor=True)
    g.grid(which="minor", color="black", lw=0.5)
    g.tick_params(which="minor", length=0)
    g.set_title("unit of comparison:\n7 lead groups x 6 waves", fontsize=8)
    return _save(fig, "F1")


FIGURES: dict[str, Callable[[], list[Path]]] = {"F1": fig_f1}
