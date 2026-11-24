"""Explanation figures F2-F7 (docs/FIGURES.md) from cached results only (.claude/rules/figures.md).

Every function takes the result paths and an output directory explicitly, so the same code renders the provisional
figures from the CPU store (results/figures_dev/, never the report) and the official ones from the GPU store
(report/figures/). Development sources: probe_val / probe_val_sub (FIGURES.md lists the fold-10 versions, used only
after the freeze). Distributions are shown as box plots with the median; n is in every title; methods are labelled on
the axis (11 methods > 8 Okabe-Ito colours: no colour coding by method).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ecgxai.data.segments import WAVES  # noqa: E402
from ecgxai.leads import GROUPS, LEADS  # noqa: E402
from ecgxai.viz.style import DIVERGING, OKABE_ITO, SEQUENTIAL, apply  # noqa: E402

CONTROLS = ("random", "input", "edge")
WAVE_COLOURS = dict(zip(WAVES, OKABE_ITO[: len(WAVES)], strict=True))


def _save(fig: plt.Figure, out: Path, fig_id: str, note: str) -> list[Path]:
    if not fig.get_constrained_layout():
        fig.tight_layout(rect=(0, 0.03, 1, 0.96))  # rotated method names must not run into the next row's titles
    if note:
        fig.text(0.01, 0.005, note, fontsize=6, color="0.4", ha="left", va="bottom")
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{fig_id}.pdf", out / f"{fig_id}.png"]
    for p in paths:
        fig.savefig(p)
    plt.close(fig)
    return paths


def _box(ax, data: dict[str, np.ndarray], ylabel: str, ref: float | None = None, log: bool = False) -> None:
    names = list(data)
    vals = [np.asarray(v, float)[np.isfinite(np.asarray(v, float))] for v in data.values()]
    ax.boxplot(vals, showfliers=False, medianprops={"color": OKABE_ITO[4]})
    ax.set_xticks(range(1, len(names) + 1), names, rotation=60, ha="right")
    for i, n in enumerate(names, 1):
        if n in CONTROLS:
            ax.get_xticklabels()[i - 1].set_style("italic")
    if ref is not None:
        ax.axhline(ref, color="0.3", lw=0.8, ls="--")
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)


def fig_f2(
    store_root: Path, run: str, split: str, methods: list[str], signals, meta, segs, out: Path, note: str = ""
) -> list[Path]:
    """F2: group-time maps of every method on one AMI and one IMI probe case (subclass model), lead II on top."""
    apply()
    from ecgxai.xai.store import AttributionStore

    st = AttributionStore(store_root)
    z0 = st.get(run, methods[0], split)
    classes = z0["meta"]["params"]["probe_classes"]
    cases = [next(i for i, c in enumerate(classes) if c == want) for want in ("AMI", "IMI")]
    fig, axes = plt.subplots(len(methods) + 1, 2, figsize=(10, 1.0 * (len(methods) + 1)), sharex=True)
    t = np.arange(z0["group_time"].shape[-1]) / 100
    for col, i in enumerate(cases):
        ecg_id = int(z0["ids"][i])
        r = int(meta.loc[ecg_id, "row"])
        ax = axes[0, col]
        ax.plot(t, np.asarray(signals[r, LEADS.index("II")]), color="k", lw=0.6)
        for w, wave in enumerate(WAVES):
            on = np.asarray(segs["seg"][r, w], bool)
            ax.fill_between(
                t, 0, 1, where=on, transform=ax.get_xaxis_transform(), color=WAVE_COLOURS[wave], alpha=0.15, lw=0
            )
        ax.set_title(f"{classes[i]} case, ecg_id {ecg_id} (lead II, waves shaded)")
        ax.set_ylabel("mV")
        for k, m in enumerate(methods, 1):
            a = st.get(run, m, split)["group_time"][i]
            lim = np.abs(a).max() or 1.0
            axes[k, col].imshow(
                a, aspect="auto", cmap=DIVERGING, vmin=-lim, vmax=lim, extent=(t[0], t[-1], len(GROUPS) - 0.5, -0.5)
            )
            axes[k, col].set_yticks(range(len(GROUPS)), GROUPS, fontsize=5)
            axes[k, col].set_ylabel(m, rotation=0, ha="right", fontsize=6)
    axes[-1, 0].set_xlabel("s")
    axes[-1, 1].set_xlabel("s")
    fig.suptitle("F2: local explanations at lead-group level (purple supports, orange opposes; symmetric per map)")
    return _save(fig, out, "F2", note)


def fig_f3(global_dir: Path, method: str, out: Path, note: str = "") -> list[Path]:
    """F3: class-wise group x wave cohort profiles of one method (mean relative density, 1 = uniform) + grouped PFI."""
    apply()
    z = np.load(global_dir / "cohort_profile.npz")
    classes = [k.split("|")[1] for k in z.files if k.startswith(f"{method}|") and k.endswith("|mean")]
    pfi = pd.read_csv(global_dir / "pfi.csv")
    pfi = pfi[pfi["unit_type"] == "group"]
    fig, axes = plt.subplots(2, len(classes), figsize=(2.2 * len(classes), 4.6), squeeze=False)
    for j, c in enumerate(classes):
        im = axes[0, j].imshow(z[f"{method}|{c}|mean"], cmap=SEQUENTIAL, aspect="auto")
        axes[0, j].set_xticks(range(len(WAVES)), WAVES, fontsize=6)
        axes[0, j].set_yticks(range(len(GROUPS)), GROUPS, fontsize=6)
        axes[0, j].set_title(f"{c} (n {int(z[f'{method}|{c}|n'])})")
        fig.colorbar(im, ax=axes[0, j], fraction=0.05)
        d = pfi[pfi["class"] == c].set_index("unit").reindex(list(GROUPS))
        axes[1, j].bar(range(len(GROUPS)), d["delta_auroc_mean"], yerr=d["delta_auroc_sd"], color=OKABE_ITO[4])
        axes[1, j].set_xticks(range(len(GROUPS)), GROUPS, rotation=60, fontsize=6)
        axes[1, j].set_ylabel("AUROC drop (PFI)" if j == 0 else "")
    fig.suptitle(f"F3: global profiles ({method}; correctly predicted probe_val positives) and grouped PFI (rank_val)")
    return _save(fig, out, "F3", note)


def fig_f4(eval_dir: Path, out: Path, note: str = "") -> list[Path]:
    """F4: cascading MPRT (median Spearman |A| by step), label randomisation and random logit per method."""
    apply()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    if (eval_dir / "mprt.parquet").is_file():
        d = pd.read_parquet(eval_dir / "mprt.parquet")
        for k, (m, g) in enumerate(d.groupby("method")):
            med = g.groupby("step")["spearman_abs"].median()
            axes[0].plot(
                med.index,
                med.values,
                marker="os^vD<>ph*x"[k % 11],
                color="0.2" if m in CONTROLS else OKABE_ITO[4],
                lw=0.8,
                label=m,
            )
        axes[0].set_xticks(
            sorted(d["step"].unique()), list(d.drop_duplicates("step").sort_values("step")["block"]), rotation=45
        )
        axes[0].set_ylabel("median Spearman |A| vs original")
        axes[0].legend(fontsize=5, ncol=2)
        axes[0].set_title(f"cascading MPRT (n {d['ecg_id'].nunique()})")
    for ax, name, title in ((axes[1], "label", "label randomisation (R4)"), (axes[2], "random_logit", "random logit")):
        f = eval_dir / f"{name}.parquet"
        if f.is_file():
            d = pd.read_parquet(f)
            _box(ax, {m: g["spearman_abs"].to_numpy() for m, g in d.groupby("method")}, "Spearman |A|")
            ax.set_title(f"{title} (n {d['ecg_id'].nunique()})")
        else:
            ax.set_title(f"{title}: not run")
    fig.suptitle("F4: randomisation sanity checks (lower = depends more on parameters / labels / class)")
    return _save(fig, out, "F4", note)


def fig_f5(eval_dir: Path, out: Path, note: str = "") -> list[Path]:
    """F5: per-sample improvement over the random floor, deletion and insertion, per replacement strategy."""
    apply()
    frames = {
        m: pd.read_parquet(eval_dir / f"{m}.parquet")
        for m in ("deletion", "insertion")
        if (eval_dir / f"{m}.parquet").is_file()
    }
    strategies = sorted(set().union(*[set(d["strategy"]) for d in frames.values()])) if frames else []
    fig, axes = plt.subplots(
        len(frames) or 1, max(1, len(strategies)), figsize=(3.6 * max(1, len(strategies)), 6), squeeze=False
    )
    for i, (mode, d) in enumerate(frames.items()):
        for j, s in enumerate(strategies):
            g = d[(d["strategy"] == s) & d["valid"]]
            imp = (g["auc_rand"] - g["auc"]) if mode == "deletion" else (g["auc"] - g["auc_rand"])
            _box(
                axes[i, j],
                {m: imp[g["method"] == m].to_numpy() for m in sorted(g["method"].unique())},
                f"{mode}: AUC gain over random",
                ref=0.0,
            )
            axes[i, j].set_title(f"{mode}, {s} (n {g['ecg_id'].nunique()})")
    fig.suptitle("F5: faithfulness under each replacement strategy (> 0 = better than a random ranking)")
    return _save(fig, out, "F5", note)


def fig_f6(eval_dir: Path, out: Path, note: str = "", seed_dir: Path | None = None) -> list[Path]:
    """F6: agreement between non-control methods at three granularities, and seed / architecture stability."""
    apply()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    if (eval_dir / "agreement.parquet").is_file():
        a = pd.read_parquet(eval_dir / "agreement.parquet")
        a = a[a["both_non_control"] & ~a["temporal"]]
        per = a.groupby(["ecg_id", "level"])["spearman"].mean().unstack("level")
        _box(axes[0], {lv: per[lv].to_numpy() for lv in ("time", "group_segment", "group") if lv in per}, "Spearman")
        axes[0].set_title(f"method agreement (pairs of non-control methods; n {len(per)})")
    sdir = seed_dir or eval_dir
    if (sdir / "seed.parquet").is_file():
        s = pd.read_parquet(sdir / "seed.parquet")
        data = {f"{m} seeds": g["spearman"].to_numpy() for m, g in s.groupby("method") if m not in CONTROLS}
        if (eval_dir / "arch.parquet").is_file():
            r = pd.read_parquet(eval_dir / "arch.parquet")
            data |= {f"{m} R1 vs R3": g["spearman"].to_numpy() for m, g in r.groupby("method") if m not in CONTROLS}
        _box(axes[1], data, "Spearman (group_segment)", ref=0.7)
        axes[1].set_title("stability across seeds / architecture (dashed: P5.2 threshold)")
    fig.suptitle("F6: agreement and stability")
    return _save(fig, out, "F6", note)


def fig_f7(eval_dir: Path, out: Path, note: str = "") -> list[Path]:
    """F7: coverage ratio per subclass and method (log scale; 1 = no better than a uniform map)."""
    apply()
    d = pd.read_parquet(eval_dir / "localization.parquet")
    subs = sorted(d["class"].unique())
    fig, axes = plt.subplots(2, (len(subs) + 1) // 2, figsize=(4 * ((len(subs) + 1) // 2), 8), squeeze=False)
    for k, c in enumerate(subs):
        ax = axes.flat[k]
        g = d[d["class"] == c]
        _box(
            ax,
            {m: x["coverage_ratio"].clip(lower=1e-3).to_numpy() for m, x in g.groupby("method")},
            "coverage ratio",
            ref=1.0,
            log=True,
        )
        ax.set_title(f"{c} (n {g['ecg_id'].nunique()})")
    for ax in list(axes.flat)[len(subs) :]:
        ax.axis("off")
    fig.suptitle("F7: localisation against clinical lead-group x wave masks (plausibility is not faithfulness, P6.3)")
    return _save(fig, out, "F7", note)


def battery_meta(eval_dir: Path) -> dict:
    v = eval_dir / "verdicts.json"
    return json.loads(v.read_text()) if v.is_file() else {}


__all__ = ["fig_f2", "fig_f3", "fig_f4", "fig_f5", "fig_f6", "fig_f7", "battery_meta"]
