"""Report figures in paper style (report v2): Fig. 1 summary, Fig. 2 randomisation checks, Fig. 3 local case,
Fig. 4 global explanation. Read only data/processed and written results (.claude/rules/figures.md); attribution maps
of the cases come from results/xai and results/cases (scripts/make_case_maps.py). Drawn at printed width with the
style of ``ecgxai.viz.style``; panels are labelled (a), (b), ...; no titles inside the figures."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from ecgxai.data import REPO_ROOT  # noqa: E402
from ecgxai.data.cache import load_meta, load_segments, load_signals  # noqa: E402
from ecgxai.data.segments import WAVES  # noqa: E402
from ecgxai.data.splits import make_splits  # noqa: E402
from ecgxai.leads import GROUPS, INDEPENDENT, LEADS, LIMB  # noqa: E402
from ecgxai.viz.style import ACCENT, ACCENT2, DIVERGING, GREYS, SEQUENTIAL, TEXTWIDTH, apply, panel, save  # noqa: E402

RES = REPO_ROOT / "results"
OUT = REPO_ROOT / "report" / "figures"
FS = 100
SUMMARY_RECORD = 7  # first NORM-only clean train record, no core fallback, no detector-added beat (rule in PROGRESS M7)
R1 = "resnet1d_wang_superdiag_s0_597f401"
M14 = RES / "xai_eval_m14" / R1
COURSE = ("saliency", "smoothgrad", "ixg", "ig_zero", "ig_lowpass", "ig_normbeat", "occlusion", "gradcam1d")
CONTROLS = ("random", "input", "edge")
NAMES = {
    "saliency": "Saliency",
    "smoothgrad": "SmoothGrad",
    "ixg": "Input×Grad",
    "ig_zero": "IG-zero",
    "ig_lowpass": "IG-low-pass",
    "ig_normbeat": "IG-NORM-beat",
    "occlusion": "Occlusion",
    "gradcam1d": "Grad-CAM-1D",
    "random": "random",
    "input": "input",
    "edge": "edge",
}
# wave shading: greys plus the accent for QRS; segments are also named in the plot (colour is never the only channel)
WAVE_SHADE = {"P": GREYS[3], "PR": GREYS[4], "QRS": ACCENT, "ST": GREYS[4], "T": GREYS[3], "TP": None}
WAVE_ALPHA = {"P": 0.45, "PR": 0.6, "QRS": 0.18, "ST": 0.6, "T": 0.45}


def _shade_waves(ax, t: np.ndarray, seg: np.ndarray, label_beat: bool = True) -> None:
    """Shade the wave segments (6, T) behind a trace; name each segment of the first complete beat."""
    for w, wave in enumerate(WAVES):
        if WAVE_SHADE[wave] is None:
            continue
        ax.fill_between(
            t, 0, 1, where=seg[w], color=WAVE_SHADE[wave], alpha=WAVE_ALPHA[wave], lw=0,
            transform=ax.get_xaxis_transform(),
        )  # fmt: skip
    if not label_beat:
        return
    qrs = np.flatnonzero(seg[WAVES.index("QRS")])
    if not len(qrs):
        return
    runs = np.split(qrs, np.flatnonzero(np.diff(qrs) > 1) + 1)
    beat = min(runs, key=lambda r: abs(r.mean() - 0.52 * len(t)))
    for wave, lo, hi in (("P", -35, 0), ("QRS", 0, 0), ("T", 0, 60)):
        w = np.flatnonzero(seg[WAVES.index(wave)])
        cand = w[(w >= beat[0] + lo) & (w <= beat[-1] + hi)] if wave != "QRS" else beat
        if len(cand):
            x = t[cand[0]] if wave == "QRS" else t[cand].mean()
            ax.text(x, 1.0, wave, transform=ax.get_xaxis_transform(), ha="left" if wave == "QRS" else "center",
                    va="bottom", fontsize=7)  # fmt: skip


# ----------------------------------------------------------------------------------------------- Fig. 1 summary


def _split_counts() -> dict[str, int]:
    meta = load_meta()
    s = make_splits(meta)
    return {k: len(v) for k, v in s.items()}


def _panel_protocol(ax) -> None:
    n = _split_counts()
    probes = json.loads((RES / "probe_ids.json").read_text())
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.55, 1.25)
    ax.axis("off")
    w = 0.55
    for f in range(8):
        ax.add_patch(Rectangle((f * w, 0), w, 0.8, fc=GREYS[4], ec="white", lw=1.2))
        ax.text(f * w + w / 2, 0.4, str(f + 1), ha="center", va="center", fontsize=7.5)
    x9 = 8 * w
    half = (10 - x9) / 4
    ax.add_patch(Rectangle((x9, 0), half, 0.8, fc=GREYS[2], ec="white", lw=1.2))
    ax.add_patch(Rectangle((x9 + half, 0), half, 0.8, fc=GREYS[3], ec="white", lw=1.2))
    ax.add_patch(Rectangle((x9 + 2 * half, 0), 2 * half, 0.8, fc=ACCENT, ec="white", lw=1.2))
    fmt = lambda v: f"{v:,}".replace(",", " ")  # noqa: E731
    ax.text(x9 / 2, 0.95, "folds 1–8", ha="center", va="bottom", fontsize=8)
    ax.text(x9 + half, 0.95, "fold 9, split by patient", ha="center", va="bottom", fontsize=8)
    ax.text(x9 + 3 * half, 0.95, "fold 10", ha="center", va="bottom", fontsize=8)
    ax.text(x9 + half / 2, 0.4, "val_a", ha="center", va="center", fontsize=7.5, color="white")
    ax.text(x9 + 1.5 * half, 0.4, "val_b", ha="center", va="center", fontsize=7.5)
    ax.text(x9 + 3 * half, 0.4, "test", ha="center", va="center", fontsize=7.5, color="white")
    ax.text(x9 / 2, -0.15, f"training, {fmt(n['train'])} records", ha="center", va="top", fontsize=7)
    notes = (
        (x9 + half / 2, f"{fmt(n['val_a'])} records\nprobes {len(probes['probe_val'])} + "
         f"{len(probes['probe_val_sub'])}\nranking {len(probes['rank_val'])}", GREYS[0]),
        (x9 + 1.5 * half, f"{fmt(n['val_b'])} records\nconformal\nonly", GREYS[0]),
        (x9 + 3 * half, f"{fmt(n['test'])} records\nprobes {len(probes['probe_test'])} + "
         f"{len(probes['probe_test_sub'])}\nopened once", ACCENT),
    )  # fmt: skip
    for x, txt, col in notes:
        ax.text(x, -0.15, txt, ha="center", va="top", fontsize=7, color=col, linespacing=1.1)


def _panel_ecg(ax) -> None:
    meta, sig, seg = load_meta(), load_signals(), load_segments()
    r = int(meta.loc[SUMMARY_RECORD, "row"])
    T = int(2.5 * FS)
    x, waves = np.asarray(sig[r])[:, :T], seg["seg"][r][:, :T].astype(bool)
    t = np.arange(T) / FS
    step = 1.25
    _shade_waves(ax, t, waves)
    for k, lead in enumerate(LEADS):
        indep = lead in INDEPENDENT
        ax.plot(t, x[k] - k * step, color=GREYS[0] if indep else GREYS[2], lw=0.6)
        ax.text(
            -0.04, -k * step, lead, ha="right", va="center", fontsize=7.5,
            color=GREYS[0] if indep else GREYS[2], style="normal" if indep else "italic",
        )  # fmt: skip
    ax.set_xlim(0, 2.5)
    ax.set_ylim(-(len(LEADS) - 0.4) * step, 1.45)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("time (s)")
    x0 = 2.56
    lo, hi = -(len(LIMB) - 1) * step - 0.4, 0.4
    ax.plot([x0, x0], [lo, hi], color=GREYS[0], lw=0.8, clip_on=False)
    ax.text(x0 + 0.04, (lo + hi) / 2, "limb\ngroup", va="center", fontsize=7.5, clip_on=False)
    for k in range(len(LIMB), len(LEADS)):
        ax.plot([x0, x0], [-k * step - 0.4, -k * step + 0.4], color=GREYS[0], lw=0.8, clip_on=False)
        ax.text(x0 + 0.04, -k * step, LEADS[k], va="center", fontsize=7.5, clip_on=False)


def _box(ax, x: float, y: float, w: float, h: float, text: str, fc: str = "white", tc: str = GREYS[0]) -> None:
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=GREYS[1], lw=0.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7, color=tc)


def _panel_battery(ax) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    checks = [
        "P2 randomisation:\nweights, labels, class",
        "P3 faithfulness:\ndeletion, insertion",
        "P4 robustness:\nnoise, amplitude",
        "P5 stability:\nseeds, architectures",
        "P6 localisation:\nclinical masks",
        "P7 salience vs reliance:\nplanted artefact",
    ]
    h, gap = 0.12, 0.045
    tops = [1.0 - i * (h + gap) for i in range(len(checks))]
    for y, c in zip(tops, checks, strict=True):
        _box(ax, 0.0, y - h, 0.6, h, c)
    mid = (tops[0] + tops[-1] - h) / 2
    ax.plot([0.6, 0.64, 0.64, 0.6], [tops[0] - h / 2, tops[0] - h / 2, tops[-1] - h / 2, tops[-1] - h / 2],
            color=GREYS[1], lw=0.6)  # fmt: skip
    ax.annotate("", xy=(0.68, mid), xytext=(0.64, mid), arrowprops={"arrowstyle": "-|>", "lw": 0.7, "color": GREYS[1]})
    _box(ax, 0.68, mid + 0.02, 0.32, 0.2, "fixed rule P9:\none label\nper method")
    ax.annotate(
        "",
        xy=(0.84, mid - 0.06),
        xytext=(0.84, mid + 0.02),
        arrowprops={"arrowstyle": "-|>", "lw": 0.7, "color": GREYS[1]},
    )
    _box(ax, 0.68, mid - 0.27, 0.32, 0.21, "fold 10:\n8 of 8 not\ntrustworthy", fc=ACCENT, tc="white")


def _ci_points(ax, labels: list[str], vals, lo, hi, colours: list[str], ylabel: str, ref: float | None = None) -> None:
    xs = np.arange(len(labels))
    for x, v, a, b, c in zip(xs, vals, lo, hi, colours, strict=True):
        ax.errorbar(
            x, v, yerr=[[v - a], [b - v]] if np.isfinite(a) else None, fmt="o", ms=3.5, color=c, lw=0.8, capsize=0
        )
    if ref is not None:
        ax.axhline(ref, color=GREYS[2], lw=0.6, ls="--")
    ax.set_xticks(xs, labels)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylabel(ylabel)


def _panel_actions(axes) -> None:
    roar = pd.read_csv(RES / "final" / "lead_reduction_roar.csv")
    r12 = roar[roar["k"] == 12].iloc[0]
    r8 = roar[roar["k"] == 8].iloc[0]
    _ci_points(
        axes[0], ["12", "8"], [r12.macro_auroc, r8.macro_auroc], [r12.ci_low, r8.ci_low],
        [r12.ci_high, r8.ci_high], [GREYS[1], ACCENT], "macro AUROC",
    )  # fmt: skip
    axes[0].set_xlabel("leads")
    fr = pd.read_csv(RES / "final" / "fairness_reweight.csv")
    to = pd.read_csv(RES / "final" / "fairness_threshold_optimizer.csv")
    base = fr[fr["model"].str.match(r"R1 s\d$")]["max_tpr_gap_FM"].astype(float).to_numpy()
    r6 = fr[fr["model"].str.match(r"R6 s\d$")]["max_tpr_gap_FM"].astype(float).to_numpy()
    tog = to[to["mitigation"].str.startswith("ThresholdOptimizer")]["max_tpr_gap_FM"].astype(float).to_numpy()
    for x, v, c, m in ((0, base, GREYS[1], "o"), (1, r6, ACCENT, "s"), (2, tog, ACCENT, "^")):
        axes[1].plot(np.full(len(v), x), v, m, ms=3.5, color=c, mfc="white" if x else c, mew=0.9)
    axes[1].set_xticks([0, 1, 2], ["R1", "R6", "TO"])
    axes[1].set_xlim(-0.6, 2.6)
    axes[1].set_ylabel("TPR gap F − M")
    axes[1].set_xlabel("fairness")
    cf = pd.read_csv(RES / "final" / "conformal.csv").iloc[0]
    axes[2].plot([0, 1], [cf.ece_before, cf.ece_after], color=GREYS[2], lw=0.6)
    axes[2].plot([0], [cf.ece_before], "o", ms=3.5, color=GREYS[1])
    axes[2].plot([1], [cf.ece_after], "o", ms=3.5, color=ACCENT)
    axes[2].set_xticks([0, 1], ["raw", "T"])
    axes[2].set_xlim(-0.6, 1.6)
    axes[2].set_ylabel("ECE")
    axes[2].set_xlabel("calibration")
    cs = pd.read_csv(RES / "posthoc" / "conformal_by_sex.csv")
    rec = cs[cs["metric"] == "recall"].set_index("group")
    _ci_points(
        axes[3], ["all", "F", "M"],
        [cf.empirical_recall, rec.loc["female", "value"], rec.loc["male", "value"]],
        [np.nan, rec.loc["female", "ci_low"], rec.loc["male", "ci_low"]],
        [np.nan, rec.loc["female", "ci_high"], rec.loc["male", "ci_high"]],
        [GREYS[1], ACCENT2, ACCENT], "recall", ref=float(cf.target_recall),
    )  # fmt: skip
    axes[3].set_xlabel("conformal sets")


def fig_summary(out: Path = OUT) -> list[Path]:
    """Fig. 1: (a) data protocol, (b) what the model sees, (c) the battery and the P9 rule. (The actions panel of v3
    repeated Table 4 and was dropped in v4; ``_panel_actions`` is kept for the gallery.)"""
    apply()
    fig = plt.figure(figsize=(TEXTWIDTH, 3.45))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.74, 2.0], hspace=0.4)
    a = fig.add_subplot(gs[0])
    _panel_protocol(a)
    panel(a, "a", x=0.0, y=0.92)
    sub = gs[1].subgridspec(1, 2, width_ratios=[1.1, 1.0], wspace=0.22)
    b = fig.add_subplot(sub[0, 0])
    _panel_ecg(b)
    panel(b, "b", x=-0.06, y=1.04)
    c = fig.add_subplot(sub[0, 1])
    _panel_battery(c)
    panel(c, "c", x=0.0, y=1.02)
    return save(fig, out, "fig1_summary")


# ------------------------------------------------------------------------------------ Fig. 2 randomisation checks


def _hbox_methods(ax, data: dict[str, np.ndarray], labels: bool) -> None:
    """Horizontal box plots, one row per method (top to bottom in ``data`` order), median in the accent colour."""
    names = list(data)
    vals = [np.asarray(v, float)[np.isfinite(np.asarray(v, float))] for v in data.values()]
    pos = np.arange(len(names))[::-1]
    bp = ax.boxplot(vals, positions=pos, vert=False, showfliers=False, widths=0.6, patch_artist=True)
    for k in range(len(names)):
        bp["boxes"][k].set(facecolor="white", edgecolor=GREYS[0], lw=0.6)
        bp["medians"][k].set(color=ACCENT, lw=1.3)
        for part in ("whiskers", "caps"):
            for line in bp[part][2 * k : 2 * k + 2]:
                line.set(color=GREYS[0], lw=0.6)
    ax.set_yticks(pos, [NAMES[n] for n in names] if labels else [""] * len(names))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def fig_sanity(battery: Path = M14 / "probe_test", post: Path | None = None, out: Path = OUT) -> list[Path]:
    """Fig. 2: (a) cascading MPRT medians, (b) label randomisation against R4, (c) random logit, on fold 10.
    The controls are left out: they do not depend on the model's parameters, labels or class."""
    apply()
    post = post or RES / "xai_eval_m14_post" / R1 / battery.name
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.05), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    d = pd.read_parquet(battery / "mprt.parquet")
    steps = d.drop_duplicates("step").sort_values("step")
    markers = dict(zip(COURSE, "os^vD<>p", strict=True))
    for m in COURSE:
        med = d[d["method"] == m].groupby("step")["spearman_abs"].median()
        hi = m in ("saliency", "smoothgrad", "gradcam1d")
        axes[0].plot(
            med.index, med.values, marker=markers[m], ms=2.8, lw=0.8, color=ACCENT if hi else GREYS[1],
            mfc="white" if m in ("smoothgrad", "ig_zero", "ig_normbeat") else None,
        )  # fmt: skip
    last = d["step"].max()
    finals = {m: d[(d["method"] == m) & (d["step"] == last)]["spearman_abs"].median() for m in COURSE}
    for ms, lab in (
        (["ig_zero", "ig_lowpass", "ig_normbeat", "ixg", "occlusion"], "IG, Input×Grad,\nocclusion"),
        (["saliency", "smoothgrad"], "Saliency,\nSmoothGrad"),
        (["gradcam1d"], "Grad-CAM-1D"),
    ):
        axes[0].text(last + 0.25, np.mean([finals[m] for m in ms]), lab, va="center", fontsize=7, linespacing=1.0)
    axes[0].set_xticks(steps["step"], [str(b) for b in steps["block"]], rotation=40, ha="right", rotation_mode="anchor")
    axes[0].set_xlim(steps["step"].min() - 0.3, last + 0.2)
    axes[0].set_ylim(0, 0.75)
    axes[0].set_ylabel("median Spearman |A|")
    axes[0].set_xlabel("re-initialised down to")
    for ax, f, lab, xl in (
        (axes[1], battery / "label.parquet", True, "Spearman |A|, R1 vs R4"),
        (axes[2], post / "random_logit.parquet", False, "Spearman |A|, other class"),
    ):
        x = pd.read_parquet(f)
        _hbox_methods(ax, {m: x[x["method"] == m]["spearman_abs"].to_numpy() for m in COURSE}, lab)
        ax.set_xlabel(xl)
    axes[1].set_xlim(-0.6, 1.0)
    axes[2].set_xlim(0, 1.0)
    panel(axes[0], "a", x=-0.2, y=1.0)
    panel(axes[1], "b", x=-0.05, y=1.0)
    panel(axes[2], "c", x=-0.05, y=1.0)
    fig.tight_layout(w_pad=0.6)
    return save(fig, out, "fig2_sanity")


# ------------------------------------------------------------------------------------------- Fig. 3 local case


def _heat(ax, a: np.ndarray, t: np.ndarray, lim: float) -> None:
    ax.imshow(
        a, aspect="auto", cmap=DIVERGING, vmin=-lim, vmax=lim, interpolation="nearest",
        extent=(t[0], t[-1] + 1 / FS, len(GROUPS) - 0.5, -0.5),
    )  # fmt: skip
    ax.set_yticks([0, 3, 6], [GROUPS[0], GROUPS[3], GROUPS[6]], fontsize=7)


def _panel_fn_case(fig, cell, t: np.ndarray, methods: tuple[str, ...] = ("ig_lowpass", "occlusion")) -> None:
    """Panel (c) of Fig. 3: the D-052 case (MI probe record missed nearest the threshold): lead II and two maps."""
    case = json.loads((RES / "cases" / "local_case_fn.json").read_text())
    meta, sig, seg = load_meta(), load_signals(), load_segments()
    eid = int(case["ecg_id"])
    r = int(meta.loc[eid, "row"])
    g = cell.subgridspec(1, 2, width_ratios=[2.15, 1], wspace=0.22)[0, 0].subgridspec(
        1 + len(methods), 1, height_ratios=[1.0] + [0.8] * len(methods), hspace=0.18
    )
    ax0 = fig.add_subplot(g[0])
    _shade_waves(ax0, t, seg["seg"][r].astype(bool), label_beat=False)
    ax0.plot(t, np.asarray(sig[r, LEADS.index("II")]), color=GREYS[0], lw=0.6)
    ax0.set_ylabel("II (mV)")
    ax0.tick_params(labelbottom=False)
    ax0.set_xlim(t[0], t[-1] + 1 / FS)
    panel(ax0, "c", x=-0.13, y=1.04)
    for k, m in enumerate(methods, 1):
        z = np.load(RES / "xai" / R1 / m / f"{case['split']}.npz", allow_pickle=True)
        a = np.asarray(z["group_time"][int(np.flatnonzero(z["ids"] == eid)[0])], float)
        ax = fig.add_subplot(g[k], sharex=ax0)
        _heat(ax, a, t, float(np.quantile(np.abs(a), 0.99)) or 1.0)
        ax.set_ylabel(NAMES[m], rotation=0, ha="right", va="center", fontsize=7.5)
        ax.tick_params(labelbottom=k == len(methods))
    ax.set_xlabel("time (s)")


def fig_local(
    out: Path = OUT, methods: tuple[str, ...] = ("ig_lowpass", "saliency", "occlusion", "gradcam1d")
) -> list[Path]:
    """Fig. 3: (a) the selected MI case (lead II and V2, waves shaded) and the signed group-time maps of four
    methods for its MI logit; (b) the R9 rho = 0.9 model on a CD record with the planted spike: lead II and the
    IG-low-pass limb-group attribution with and without the spike."""
    apply()
    case = json.loads((RES / "cases" / "local_case.json").read_text())
    split = case["split"]
    meta, sig, seg = load_meta(), load_signals(), load_segments()
    eid = int(case["ecg_id"])
    r = int(meta.loc[eid, "row"])
    T = 1000
    t = np.arange(T) / FS
    maps = {}
    for m in methods:
        z = np.load(RES / "xai" / R1 / m / f"{split}.npz", allow_pickle=True)
        i = int(np.flatnonzero(z["ids"] == eid)[0])
        maps[m] = np.asarray(z["group_time"][i], float)
    fig = plt.figure(figsize=(TEXTWIDTH, 3.25))
    gs = fig.add_gridspec(1, 1)[0].subgridspec(2 + len(methods), 2, width_ratios=[2.15, 1],
                              height_ratios=[1.0, 1.0] + [0.62] * len(methods), hspace=0.18, wspace=0.22)  # fmt: skip
    waves = seg["seg"][r].astype(bool)
    axes = [fig.add_subplot(gs[0, 0])]
    for k in range(1, 2 + len(methods)):
        axes.append(fig.add_subplot(gs[k, 0], sharex=axes[0]))
    for ax, lead in ((axes[0], "II"), (axes[1], "V2")):
        _shade_waves(ax, t, waves, label_beat=False)
        ax.plot(t, np.asarray(sig[r, LEADS.index(lead)]), color=GREYS[0], lw=0.6)
        ax.set_ylabel(f"{lead} (mV)")
        ax.tick_params(labelbottom=False)
    for ax, m in zip(axes[2:], methods, strict=True):
        a = maps[m]
        _heat(ax, a, t, float(np.quantile(np.abs(a), 0.99)) or 1.0)  # robust symmetric limits
        ax.set_ylabel(NAMES[m], rotation=0, ha="right", va="center", fontsize=7.5)
        ax.tick_params(labelbottom=ax is axes[-1])
    axes[-1].set_xlabel("time (s)")
    panel(axes[0], "a", x=-0.13, y=1.08)
    sp = np.load(RES / "cases" / "r9_spike_case.npz")
    mask = sp["mask"].astype(bool)
    on = np.flatnonzero(mask)
    c = on[len(on) // 2] if len(on) else 500
    w0, w1 = max(0, c - 120), min(T, c + 130)
    tt = t[w0:w1]
    b0 = fig.add_subplot(gs[0:2, 1])
    b0.plot(tt, sp["x_spike"][LEADS.index("II"), w0:w1], color=GREYS[0], lw=0.6)
    for s in on[(on >= w0) & (on < w1)]:
        b0.axvline(t[s], color=ACCENT2, lw=0.6, ls=":")
    b0.set_ylabel("II (mV)")
    b0.tick_params(labelbottom=False)
    panel(b0, "b", x=-0.22, y=1.04)
    b1 = fig.add_subplot(gs[2:, 1], sharex=b0)
    limb = GROUPS.index("limb")
    lim = float(np.abs(sp["group_time_spike"][limb, w0:w1]).max()) or 1.0
    b1.plot(tt, sp["group_time_spike"][limb, w0:w1] / lim, color=ACCENT, lw=0.8, label="with spike", zorder=2)
    b1.plot(tt, sp["group_time_clean"][limb, w0:w1] / lim, color=GREYS[0], lw=0.9, ls=(0, (2.5, 1.5)),
            label="without spike", zorder=3)  # fmt: skip
    for s in on[(on >= w0) & (on < w1)]:
        b1.axvline(t[s], color=ACCENT2, lw=0.6, ls=":")
    b1.set_ylabel("IG-low-pass, limb (scaled)")
    b1.set_xlabel("time (s)")
    b1.legend(loc="upper left", fontsize=7, handlelength=1.2, bbox_to_anchor=(0.0, 0.93))
    b1.text(
        0.98, 0.6, f"CD logit {float(sp['logit_clean']):.1f} → {float(sp['logit_spike']):.1f}".replace("-", "\u2212"),
        transform=b1.transAxes, ha="right", va="top", fontsize=7.5,
    )  # fmt: skip
    return save(fig, out, "fig3_local")


# ------------------------------------------------------------------------------------------ Fig. 4 global


def _ebm_shape(ax, shapes: pd.DataFrame, cls: str, term: str, xlabel: str, xmax: float) -> None:
    d = shapes[(shapes["class"] == cls) & (shapes["term"] == term)]
    x = np.r_[d["x_low"].to_numpy(), d["x_high"].to_numpy()[-1]]
    y = np.r_[d["score"].to_numpy(), d["score"].to_numpy()[-1]]
    ax.step(x, y, where="post", color=ACCENT, lw=1.0)
    ax.axhline(0, color=GREYS[2], lw=0.6, ls="--")
    ax.set_xlim(x[0], xmax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"{cls} logit term")
    ax.yaxis.set_major_locator(MaxNLocator(4))


def fig_global(out: Path = OUT) -> list[Path]:
    """Fig. 4: (a) grouped permutation importance per lead group and class, (b) AUROC drop when one wave is removed
    (interpolation), on fold 10, R1 seed 0; (c) an EBM shape function (D-050) and (d) the EBM term contributions
    to the MI logit of the local case of Fig. 3a."""
    apply()
    classes = ["NORM", "MI", "STTC", "CD", "HYP"]
    pfi = pd.read_csv(RES / "final" / "pfi.csv")
    pfi = pfi[pfi["unit_type"] == "group"].pivot(index="unit", columns="class", values="delta_auroc_mean")
    pfi = pfi.reindex(index=list(GROUPS), columns=classes)
    wa = pd.read_csv(RES / "final" / "wave_ablation.csv")
    wa = wa[wa["strategy"] == "interp"].pivot(index="wave", columns="class", values="delta_auroc")
    wa = wa.reindex(index=[w for w in WAVES if w in wa.index], columns=classes)
    fig = plt.figure(figsize=(TEXTWIDTH, 3.45))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.85, 1.2], hspace=0.62)
    top = outer[0].subgridspec(1, 2, wspace=0.18)
    axes = [fig.add_subplot(top[0, 0]), fig.add_subplot(top[0, 1])]
    vmax = float(np.nanmax([pfi.to_numpy().max(), wa.to_numpy().max()]))
    for ax, d, xl in ((axes[0], pfi, "lead group"), (axes[1], wa, "wave removed")):
        im = ax.imshow(d.to_numpy().T, cmap=SEQUENTIAL, vmin=0, vmax=vmax, aspect="auto")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xticks(range(len(d.index)), d.index)
        ax.set_xlabel(xl)
        for (i, j), v in np.ndenumerate(d.to_numpy()):
            ax.text(i, j, f"{v:.2f}".replace("-0.00", "0.00"), ha="center", va="center", fontsize=6.5,
                    color="white" if v < 0.6 * vmax else GREYS[0])  # fmt: skip
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("AUROC drop")
    cb.outline.set_linewidth(0.4)
    panel(axes[0], "a", x=-0.12, y=1.02)
    panel(axes[1], "b", x=-0.12, y=1.02)
    bottom = outer[1].subgridspec(1, 2, wspace=0.55, width_ratios=[1, 1.15])
    shapes = pd.read_csv(RES / "posthoc" / "ebm_shapes.csv")
    c = fig.add_subplot(bottom[0, 0])
    _ebm_shape(c, shapes, "CD", "Rp_Amp_V1", "R\u2032 amplitude in V1 (mV)", 0.6)
    panel(c, "c", x=-0.32, y=1.04)
    loc = pd.read_csv(RES / "posthoc" / "ebm_local.csv")
    loc = loc[loc["class"] == "MI"].head(6).iloc[::-1]
    e = fig.add_subplot(bottom[0, 1])
    e.barh(range(len(loc)), loc["contribution"], color=ACCENT, height=0.6)
    e.set_yticks(range(len(loc)), [t.replace("_", " ").replace(" & ", " ×\n") for t in loc["term"]], fontsize=6.5)
    e.set_xlabel("contribution to MI logit")
    e.axvline(0, color=GREYS[2], lw=0.6)
    panel(e, "d", x=-0.42, y=1.04)
    return save(fig, out, "fig4_global")


PAPER_FIGURES = {"fig1": fig_summary, "fig2": fig_sanity, "fig3": fig_local, "fig4": fig_global}

__all__ = ["fig_summary", "fig_sanity", "fig_local", "fig_global", "PAPER_FIGURES"]
