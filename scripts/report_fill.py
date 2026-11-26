"""Mechanical close of the report: development numbers -> fold-10 numbers (M15).

uv run python scripts/report_fill.py build   # report/main.md -> report/main.template.md + report/values_dev.json
uv run python scripts/report_fill.py dev     # render the template with values_dev.json (must equal main.md)
uv run python scripts/report_fill.py final   # after the frozen evaluation is imported: values from results/final and
                                             # the fold-10 probe-set outputs -> report/values_final.json,
                                             # report/main.md, and report/fill_report.md with what is left to do

The template replaces each number that has a fold-10 counterpart by {{key}}; SPECS lists them with the exact context
they sit in (the value between « »), so `build` fails if the text moved. Numbers that are development by design (the
IG-baseline choice, R4b's training AUROC, the CPU-vs-GPU check, the R9 population term on val_a) keep their value and
get an explicit "(development)" tag in the final render. `final` never invents a number: a value it cannot compute is
rendered as **[MISSING key]** and listed. It also re-evaluates the qualitative claims written on development numbers
(CLAIMS) and lists those that change, plus every sentence that still mentions val_a, in-sample or a [FINAL] /
[DEV] marker, for a manual edit. It reads written outputs only and refuses to run before results/final exists.
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd

from ecgxai.data import REPO_ROOT

REPORT = REPO_ROOT / "report"
RES = REPO_ROOT / "results"
R1 = "resnet1d_wang_superdiag_s0_597f401"
TEST_PROBE = "probe_test"  # the fold-10 probe set (read only after the frozen evaluation, as its outputs)
NON_CTRL = ["saliency", "smoothgrad", "ixg", "ig_zero", "ig_lowpass", "ig_normbeat", "occlusion", "gradcam1d"]

# (key, context with the value between « »). The value is what the development render shows.
SPECS = [
    ("r1_mean", "macro AUROC «0.936» averaged over five"),
    ("t1_fold10", "seeds on val_a [DEV] (fold 10 «[FINAL]», against a reference"),
    ("r3_range", "The second architecture is no better\n(«0.936-0.939» [DEV])"),
    ("ebm", "which matches the CNN at «0.936» [DEV] (overlapping"),
    ("t1_f_r1", "| 0.935-0.937 (mean 0.936) | «[FINAL]» |"),
    ("t1_f_r3", "| 0.936-0.939 | «[FINAL]» |"),
    ("t1_f_ebm", "| 0.936 (0.928-0.945) | «[FINAL]» |"),
    ("t1_f_lr", "| 0.917 (0.907-0.928) | «[FINAL]» |"),
    ("t1_f_lrage", "| 0.680 / 0.500 | «[FINAL]» |"),
    ("mprt_ig", "is still «0.49-0.54» for IG"),
    ("mprt_sal", "and «0.26» for Saliency and SmoothGrad"),
    ("mprt_gc", "Only Grad-CAM-1D falls clearly («0.14»)"),
    ("p22_delta", "the similarities move little for most methods «($-0.03$ to $+0.07$)» but"),
    ("p22_gc_r4", "(similarity «$-0.01$»)"),
    ("p22_gc_r4b", "rises to «0.22» (paired CI"),
    ("p22_gc_ci", "(paired CI of the change «0.19-0.28»)"),
    ("p22_ixg", "The Input x Gradient flip\nsits on the bound («0.501»)"),
    ("p23", "gives\nsimilarities of «0.56-0.71» for every method"),
    ("dev_tag_p36", "IG-NORM-beat passes everywhere «[DEV]»"),
    ("dev_tag_igsel", "same baseline wins with the mean strategy alone «[DEV]»"),
    ("p41_final", "the controls included (development, probe_val); on fold\n10 «[FINAL]». The bound"),
    ("p41x_dev_low", "the maps change «2.0-3.1» times as much for occlusion"),
    ("p41x_dev_high", "and «4.7-7.5» times as much for SmoothGrad"),
    ("p41x_final", "Saliency (development, probe_val); on fold 10\n«[FINAL]». The local Lipschitz"),
    (
        "p3n_dev",
        "and counted: «121 valid and 4 excluded of 125 under each of zero, mean and\ninterpolation» (development",
    ),
    ("p3n_final", "probe_val); on fold 10 «[FINAL]».\n\nIG completeness"),
    ("amp_igzero", "flags IG-zero (median «0.64»)"),
    ("p5_sal", "(median Spearman «0.91 and 0.90» at"),
    ("p5_arch", "and across architectures («0.87 and 0.86»)"),
    ("p5_lp_occ", "IG-low-pass and occlusion are stable across\nseeds («0.73»)"),
    ("p5_unstable", "Input x Gradient («0.66-0.69»)"),
    ("p5_gc", "and Grad-CAM-1D («0.63») are not"),
    ("p5_gc_arch", "barely agrees across architectures («0.15»)"),
    ("p5_n", "compare s0 with s1-s4 («n = 500»)"),
    ("agree_mean", "(mean Spearman «0.55» at\nlead-group x wave level"),
    ("agree_range", "from «0.40 to 0.997» for Saliency"),
    ("agree_edge", "model-agnostic edge map («0.51-0.64»)"),
    ("loc_lafb", "up to «22-27» for LAFB"),
    ("loc_n", "for LAFB; «n = 15» per subclass"),
    ("posthoc_lp", "IG-low-pass then sits «1.8-12» times"),
    ("posthoc_edge", "the edge detector is also above random for «five» of them"),
    ("r9_rho9", "$|\\Delta\\mathrm{logit}|$ «5.7 and 8.0» in the two seeds"),
    ("r9_rho0", "but the median $|\\Delta\\mathrm{logit}|$ is «0.17 and\n0.15», above"),
    ("r9_cr0", "already give the spike «1.2-3.7» times its share"),
    ("r9_cr9", "and IG up to «10» times at"),
    ("t2_f_saliency", "| Saliency | inconcl. | inconcl. | faithful | n/a | stable | not trustworthy | «[FINAL]» |"),
    ("t2_f_smoothgrad", "| SmoothGrad | inconcl. | inconcl. | faithful | n/a | stable | not trustworthy | «[FINAL]» |"),
    (
        "t2_f_ixg",
        "| Input x Gradient | inconcl. | inconcl. | not faithful | n/a | not stable | not trustworthy | «[FINAL]» |",
    ),
    ("t2_f_ig_zero", "| IG-zero | fail | inconcl. | not faithful | fail | not stable | not trustworthy | «[FINAL]» |"),
    ("t2_f_ig_lowpass", "| IG-low-pass | fail | fail | not faithful | pass | stable | not trustworthy | «[FINAL]» |"),
    (
        "t2_f_ig_normbeat",
        "| IG-NORM-beat | fail | inconcl. | faithful | pass | not stable | not trustworthy | «[FINAL]» |",
    ),
    ("t2_f_occlusion", "| Occlusion | fail | fail | faithful | n/a | stable | not trustworthy | «[FINAL]» |"),
    (
        "t2_f_gradcam1d",
        "| Grad-CAM-1D | inconcl. | pass | partially | n/a | not stable | use with caution | «[FINAL]» |",
    ),
    ("pfi_limb", "lowers the AUROC by «0.15-0.20» for"),
    ("pfi_hyp", "the largest drop is V5 («0.12»)"),
    ("roar_k8", "(difference «$-0.002$», CI"),
    ("roar_k8_ci", "CI «$-0.005$ to\n$0.002$», equivalence"),
    ("roar_k1", "(k = 1: «$-0.008$», CI"),
    ("roar_k1_ci", "CI\n«$-0.022$ to $0.007$»; k = 6"),
    ("roar_k6", "k = 6: «$+0.003$», CI"),
    ("roar_k6_ci", "CI «$-0.0003$ to $0.007$»), and at k = 2"),
    ("roar_xai_clin", "subset (I) by «0.017», and"),
    ("roar_clin_rand", "worse than a random single lead «($-0.025$, CI $-0.037$ to $-0.012$)».\nEach"),
    ("fair_auc", "barely differs by sex («0.935 vs 0.935» for R1 s0)"),
    ("fair_gap", "TPR gap over classes is «0.08-0.11» at"),
    ("fair_r6", "the gap fell by «27 %, 0 % and $-11$ %» in the three seeds"),
    ("fair_pool", "the pooled drop is «5 %» with a CI"),
    ("fair_pool_ci", "with a CI\nfrom «$-92$ % to $+23$ %»"),
    ("fair_to", "closes the gap by «78-93 %» on the same data"),
    ("fair_f1", "F1 does («0.767 to 0.750» for s0)"),
    ("noise_seeds", "the AUROC changed by «$-0.005$, $+0.002$ and $-0.009$», pooled"),
    ("noise_pool", "pooled «$-0.004$» (CI"),
    ("noise_pool_ci", "(CI «$-0.010$ to $0.002$»), so P8.4"),
    ("noise_drift_n", "baseline drift («n = 94»)"),
    ("noise_static", "static noise\n(«n = 162; 0.915-0.928 for R7 against 0.926-0.939 for R1»)"),
    ("noise_burst_n", "Burst noise («n = 27»)"),
    ("cal_ece", "error from «0.028 to 0.025» and"),
    ("cal_classes", "improves «four» of five classes"),
    ("cal_recall", "empirical recall of «0.924» on"),
    ("cal_size", "with «1.82» labels per record"),
    ("cal_sex", "same for women and men («1.81 vs 1.82»)"),
    ("fig_sanity", "](«F4_dev.pdf»){width=88%}"),
]


# --------------------------------------------------------------------------------------------- template
def build(md: str) -> tuple[str, dict]:
    """Template and development values from the current report (each context must occur exactly once)."""
    values = {}
    for key, ctx in SPECS:
        pre, rest = ctx.split("«", 1)
        val, post = rest.split("»", 1)
        plain = pre + val + post
        n = md.count(plain)
        if n != 1:
            raise SystemExit(f"{key}: context found {n} times: {plain!r}")
        md = md.replace(plain, pre + "{{" + key + "}}" + post)
        values[key] = val
    return md, values


def render(template: str, values: dict) -> str:
    return re.sub(r"\{\{(\w+)\}\}", lambda m: values.get(m.group(1), f"**[MISSING {m.group(1)}]**"), template)


# --------------------------------------------------------------------------------------------- final values
def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def rng(vals, fmt=f2, sep="-"):
    lo, hi = fmt(min(vals)), fmt(max(vals))
    return lo if lo == hi else f"{lo}{sep}{hi}"


def m(x, fmt=f3, plus=True):
    """Signed number in LaTeX math, as the report writes deltas (no "+" on CI upper bounds)."""
    return f"${'+' if (x > 0 and plus) else ''}{fmt(x)}$"


def pair(a, b, fmt=f2):
    return f"{fmt(a)} and {fmt(b)}"


def pct(x, signed=False):
    if x < 0:
        return f"$-{100 * abs(x):.0f}$ %"
    return f"$+{100 * x:.0f}$ %" if signed and x > 0 else f"{100 * x:.0f} %"


class Final:
    """Accessors for the written fold-10 outputs (results/final and the DGX probe-set batteries)."""

    def __init__(self, res: Path = RES):
        self.res, self.final = res, res / "final"
        if not (self.final / "MANIFEST.json").is_file():
            raise SystemExit("results/final/MANIFEST.json missing: import the frozen evaluation first")
        b = res / "xai_eval_m14" / R1 / TEST_PROBE
        self.summ = pd.read_csv(b / "summary.csv")
        self.verd = json.loads((b / "verdicts.json").read_text())["verdicts"]
        self.r4b = res / "xai_eval_m14_r4b" / R1 / TEST_PROBE
        self.post = res / "xai_eval_m14_post" / R1 / TEST_PROBE
        self.mm = pd.read_csv(self.final / "model_metrics.csv")

    def med(self, check, method, metric, summ=None, **kw):
        s = self.summ if summ is None else summ
        q = s[(s.check == check) & (s.method == method) & (s.metric == metric)]
        for k, v in kw.items():
            q = q[q[k] == v]
        return float(q["median"].iloc[0])

    def auroc(self, prefix):
        return self.mm[self.mm.model.astype(str).str.match(prefix)]


def final_values(F: Final) -> dict:
    v, err = {}, {}

    def put(key, fn):
        try:
            v[key] = fn()
        except Exception as e:  # noqa: BLE001 - every failure becomes a listed MISSING key
            err[key] = f"{type(e).__name__}: {e}"

    r1 = lambda: F.auroc(r"resnet1d_wang_superdiag_s\d+_")  # noqa: E731
    r3 = lambda: F.auroc(r"xresnet1d50_superdiag_s\d+_")  # noqa: E731
    row = lambda name: F.mm[F.mm.model == name].iloc[0]  # noqa: E731
    put("r1_mean", lambda: f3(r1()["macro_auroc"].mean()))
    put("t1_fold10", lambda: f"{f3(row('R1 seeds 0-2 (P1.2)')['macro_auroc'])} for seeds 0-2")
    put("r3_range", lambda: rng(r3()["macro_auroc"], f3))
    put("ebm", lambda: f3(row("ebm_features")["macro_auroc"]))
    put("t1_f_r1", lambda: f"{rng(r1()['macro_auroc'], f3)} (mean {f3(r1()['macro_auroc'].mean())})")
    put("t1_f_r3", lambda: rng(r3()["macro_auroc"], f3))
    for key, name in (("t1_f_ebm", "ebm_features"), ("t1_f_lr", "lr_features")):
        put(
            key,
            lambda name=name: f"{f3(row(name)['macro_auroc'])} ({f3(row(name)['ci_low'])}-{f3(row(name)['ci_high'])})",
        )
    put("t1_f_lrage", lambda: f"{f3(row('lr_age_sex')['macro_auroc'])} / {f3(row('prevalence')['macro_auroc'])}")

    last = lambda mth: F.summ[(F.summ.check == "mprt") & (F.summ.method == mth)].sort_values("step")["median"].iloc[-1]  # noqa: E731
    put("mprt_ig", lambda: rng([last(x) for x in ("ig_zero", "ig_lowpass", "ig_normbeat", "ixg", "occlusion")]))
    put(
        "mprt_sal",
        lambda: (
            f2(last("saliency"))
            if f2(last("saliency")) == f2(last("smoothgrad"))
            else pair(last("saliency"), last("smoothgrad"))
        ),
    )
    put("mprt_gc", lambda: f2(last("gradcam1d")))
    r4b = lambda: pd.read_csv(F.r4b / "summary.csv")  # noqa: E731
    lab = lambda mth, s=None: F.med("label", mth, "spearman_abs", s)  # noqa: E731
    put(
        "p22_delta",
        lambda: (
            "("
            + " to ".join(
                m(x, f2)
                for x in (
                    min(lab(x, r4b()) - lab(x) for x in NON_CTRL if x != "gradcam1d"),
                    max(lab(x, r4b()) - lab(x) for x in NON_CTRL if x != "gradcam1d"),
                )
            )
            + ")"
        ),
    )
    put("p22_gc_r4", lambda: m(lab("gradcam1d"), f2))
    put("p22_gc_r4b", lambda: f2(lab("gradcam1d", r4b())))
    put("p22_gc_ci", lambda: paired_ci(F))
    put("p22_ixg", lambda: f3(lab("ixg", r4b())))
    put(
        "p23",
        lambda: rng([F.med("random_logit", x, "spearman_abs", pd.read_csv(F.post / "summary.csv")) for x in NON_CTRL]),
    )
    v["dev_tag_p36"] = "(development probe set; these runs fixed the default baseline)"
    v["dev_tag_igsel"] = "(development)"
    put("p41_final", lambda: "every method is " + p41_text(F))
    v2 = F.res / "xai_eval_v2" / R1 / "probe_val"
    m14 = F.res / "xai_eval_m14" / R1 / TEST_PROBE
    put("p41x_dev_low", lambda: p41x(v2, LOW_SENS))
    put("p41x_dev_high", lambda: p41x(v2, HIGH_SENS))
    put("p41x_final", lambda: f"{p41x(m14, LOW_SENS)} and {p41x(m14, HIGH_SENS)} times respectively")
    put("p3n_dev", lambda: p3n(pd.read_csv(v2 / "summary.csv")))
    put("p3n_final", lambda: p3n(F.summ))
    put("amp_igzero", lambda: f2(F.med("amplitude", "ig_zero", "spearman")))
    seed = lambda mth: F.med("seed", mth, "spearman")  # noqa: E731
    arch = lambda mth: F.med("arch", mth, "spearman")  # noqa: E731
    put("p5_sal", lambda: pair(seed("saliency"), seed("smoothgrad")))
    put("p5_arch", lambda: pair(arch("saliency"), arch("smoothgrad")))
    put(
        "p5_lp_occ",
        lambda: (
            f2(seed("ig_lowpass"))
            if f2(seed("ig_lowpass")) == f2(seed("occlusion"))
            else pair(seed("ig_lowpass"), seed("occlusion"))
        ),
    )
    put("p5_unstable", lambda: rng([seed(x) for x in ("ig_zero", "ig_normbeat", "ixg")]))
    put("p5_gc", lambda: f2(seed("gradcam1d")))
    put("p5_gc_arch", lambda: f2(arch("gradcam1d")))
    put("p5_n", lambda: f"n = {int(F.summ[(F.summ.check == 'seed') & (F.summ.method == 'saliency')]['n'].iloc[0])}")
    put("agree_mean", lambda: f2(agreement(F)[0]))
    put("agree_range", lambda: f"{f2(agreement(F)[1])} to {f3(agreement(F)[2])}")
    put("agree_edge", lambda: rng([agreement_pair(F, "edge", x) for x in ("ig_zero", "ig_lowpass", "ig_normbeat")]))
    loc = lambda mth, c: F.med("localization", mth, "coverage_ratio", subclass=c)  # noqa: E731
    put(
        "loc_lafb",
        lambda: rng([loc(x, "LAFB") for x in ("ig_zero", "ig_lowpass", "ig_normbeat")], lambda x: f"{x:.0f}"),
    )
    put(
        "loc_n",
        lambda: f"n = {int(F.summ[(F.summ.check == 'localization') & (F.summ.metric == 'coverage_ratio')]['n'].min())}",
    )
    ph = lambda: pd.read_csv(F.res / "posthoc" / f"p6_vs_random_{TEST_PROBE}.csv")  # noqa: E731
    put(
        "posthoc_lp",
        lambda: rng(
            ph()[ph().method == "ig_lowpass"]["median_ratio_to_random"], lambda x: f"{x:.1f}" if x < 10 else f"{x:.0f}"
        ),
    )
    put("posthoc_edge", lambda: WORDS[int(ph()[(ph().method == "edge")]["above_random"].sum())])
    rel = lambda: json.loads((F.final / "reliance.json").read_text())["per_seed_summary"]  # noqa: E731
    dl = lambda s, r: rel()[str(s)][str(r)]["abs_dlogit_median"]  # noqa: E731
    put("r9_rho9", lambda: pair(dl(0, 0.9), dl(1, 0.9), lambda x: f"{x:.1f}"))
    put("r9_rho0", lambda: pair(dl(0, 0.0), dl(1, 0.0)).replace(" and ", " and\n"))
    cr = lambda s, r, mth: rel()[str(s)][str(r)]["cr"][mth][0]  # noqa: E731
    put(
        "r9_cr0",
        lambda: rng(
            [
                cr(s, 0.0, x)
                for s in (0, 1)
                for x in ("ig_zero", "ig_lowpass", "ig_normbeat", "ixg", "occlusion", "gradcam1d")
            ],
            lambda x: f"{x:.1f}",
        ),
    )
    put("r9_cr9", lambda: f"{max(cr(s, 0.9, x) for s in (0, 1) for x in ('ig_zero', 'ig_lowpass', 'ig_normbeat')):.0f}")

    def fig():
        src = F.res / "figures_final" / "F4.pdf"
        if not src.is_file():
            raise FileNotFoundError(src)
        (REPORT / "figures" / "F4_final.pdf").write_bytes(src.read_bytes())
        return "F4_final.pdf"

    put("fig_sanity", fig)
    labels = t2_labels(F)
    for mth in NON_CTRL:
        put(f"t2_f_{mth}", lambda mth=mth: labels[mth].replace("_", " "))
    put_actions(F, put)
    return v, err


def numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric columns of a table that also holds a text summary row (mean +/- sd) stay numeric."""
    for c in df.columns:
        if c not in ("model", "mitigation", "subset", "selection", "leads", "eval", "source"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


WORDS = ["none", "one", "two", "three", "four", "five", "six"]


def paired_ci(F: Final) -> str:
    from ecgxai.xai_eval.criteria import load_prereg
    from ecgxai.xai_eval.stats import median_ci

    a = pd.read_parquet(F.res / "xai_eval_m14" / R1 / TEST_PROBE / "label.parquet")
    b = pd.read_parquet(F.r4b / "label.parquet")
    k = ["ecg_id", "method"]
    j = a[a.method == "gradcam1d"][k + ["patient_id", "spearman_abs"]].merge(
        b[b.method == "gradcam1d"][k + ["spearman_abs"]], on=k, suffixes=("_r4", "_r4b")
    )
    p0 = load_prereg()["P0"]
    _, lo, hi = median_ci(
        (j.spearman_abs_r4b - j.spearman_abs_r4).to_numpy(),
        j.patient_id.to_numpy(),
        p0["bootstrap_n"],
        p0["bootstrap_seed"],
        p0["ci_level"],
    )
    return f"{f2(lo)}-{f2(hi)}"


LOW_SENS = ["occlusion", "gradcam1d", "ig_zero", "ig_lowpass", "ig_normbeat"]
HIGH_SENS = ["smoothgrad", "ixg", "saliency"]


def p41x(battery: Path, methods: list[str]) -> str:
    """Range of the D-045 ratio to the input control over ``methods`` (scripts/posthoc_p41.py output)."""
    t = pd.read_csv(battery / "p41_vs_input.csv").set_index("method")
    return rng([t.loc[m_, "ratio_to_input"] for m_ in methods], lambda x: f"{x:.1f}")


def p3n(summary: pd.DataFrame) -> str:
    """Valid / excluded samples per replacement strategy (SPEC §9 exclusion), from the battery summary."""
    q = summary[summary.check == "P3.1_deletion"].drop_duplicates("strategy").set_index("strategy")
    parts = [f"{s} {int(q.loc[s, 'n'])}/{int(q.loc[s, 'n'] + q.loc[s, 'n_nan'])}" for s in q.index]
    return "valid of all: " + ", ".join(parts)


def p41_text(F: Final) -> str:
    rob = [x for x in NON_CTRL if F.verd.get(x, {}).get("P4.1") == "robust"]
    not_rob = [x for x in NON_CTRL if F.verd.get(x, {}).get("P4.1") not in (None, "robust")]
    return f"(robust: {', '.join(rob) or 'none'}; not robust: {', '.join(not_rob) or 'none'})"


def agreement(F: Final):
    a = F.summ[(F.summ.check == "agreement") & (F.summ.level == "group_segment")]
    a = a[a.method.apply(lambda p: not set(p.split("|")) & {"random", "input", "edge"})]
    return a["median"].mean(), a["median"].min(), a["median"].max()


def agreement_pair(F: Final, x, y):
    a = F.summ[(F.summ.check == "agreement") & (F.summ.level == "group_segment")]
    q = a[a.method.isin([f"{x}|{y}", f"{y}|{x}"])]
    return float(q["median"].iloc[0])


def t2_labels(F: Final) -> dict:
    from ecgxai.viz.tables import t2
    from ecgxai.xai.registry import METHOD_SETS
    from ecgxai.xai_eval.criteria import load_prereg

    sc = json.loads((F.final / "scorecard_inputs.json").read_text())
    methods = [x for x in METHOD_SETS["course"] if x in sc["verdicts"]]
    return t2(sc["verdicts"], load_prereg(), methods).set_index("method")["label"].to_dict()


def put_actions(F: Final, put) -> None:
    fin = F.final
    pfi = lambda: pd.read_csv(fin / "pfi.csv")  # noqa: E731
    g = lambda: pfi()[pfi().unit_type == "group"]  # noqa: E731
    put(
        "pfi_limb",
        lambda: rng(g()[(g().unit == "limb") & g()["class"].isin(["NORM", "MI", "STTC", "CD"])]["delta_auroc_mean"]),
    )
    put("pfi_hyp", lambda: f2(g()[(g().unit == "V5") & (g()["class"] == "HYP")]["delta_auroc_mean"].iloc[0]))
    roar = lambda: pd.read_csv(fin / "lead_reduction_roar.csv")  # noqa: E731
    k8 = lambda: roar()[roar().k == 8].iloc[0]  # noqa: E731
    put("roar_k8", lambda: m(k8()["delta_vs_12lead"]))
    put("roar_k8_ci", lambda: f"{m(k8()['delta12_ci_low'])} to\n{m(k8()['delta12_ci_high'], plus=False)}")
    xr = lambda k: roar()[(roar().k == k) & roar().selection.str.startswith("xai")].iloc[0]  # noqa: E731
    put("roar_k1", lambda: m(xr(1)["delta_vs_random"]))
    put("roar_k1_ci", lambda: f"{m(xr(1)['delta_ci_low'])} to {m(xr(1)['delta_ci_high'], plus=False)}")
    put("roar_k6", lambda: m(xr(6)["delta_vs_random"]))
    put(
        "roar_k6_ci",
        lambda: f"{m(xr(6)['delta_ci_low'], lambda x: f'{x:.4f}')} to {m(xr(6)['delta_ci_high'], plus=False)}",
    )
    put("roar_xai_clin", lambda: f3(xr(1)["delta_vs_clinical"]))
    cl = lambda: roar()[(roar().k == 1) & (roar().selection == "clinical")].iloc[0]  # noqa: E731
    put(
        "roar_clin_rand",
        lambda: (
            f"({m(cl()['delta_vs_random'])}, CI {m(cl()['delta_ci_low'])} to {m(cl()['delta_ci_high'], plus=False)})"
        ),
    )
    fr = lambda: numeric(pd.read_csv(fin / "fairness_reweight.csv"))  # noqa: E731
    r1s = lambda s: fr()[fr().model == f"R1 s{s}"].iloc[0]  # noqa: E731
    put("fair_auc", lambda: f"{f3(r1s(0)['auroc_F'])} vs {f3(r1s(0)['auroc_M'])}")
    put("fair_gap", lambda: rng([r1s(s)["max_tpr_gap_FM"] for s in range(3)]))
    r6 = lambda s: fr()[fr().model == f"R6 s{s}"].iloc[0]  # noqa: E731
    put(
        "fair_r6",
        lambda: ", ".join(pct(r6(s)["tpr_gap_rel_drop"]) for s in range(2)) + " and " + pct(r6(2)["tpr_gap_rel_drop"]),
    )
    pool = lambda: fr()[fr().model.astype(str).str.contains("pooled")].iloc[0]  # noqa: E731
    put("fair_pool", lambda: pct(pool()["mean_rel_tpr_gap_drop"]))
    put("fair_pool_ci", lambda: f"{pct(pool()['drop_ci_low'], True)} to {pct(pool()['drop_ci_high'], True)}")
    to = lambda: pd.read_csv(fin / "fairness_threshold_optimizer.csv")  # noqa: E731
    tor = lambda: to()[to().mitigation.str.startswith("ThresholdOptimizer")]  # noqa: E731
    put("fair_to", lambda: f"{100 * tor()['tpr_gap_rel_drop'].min():.0f}-{100 * tor()['tpr_gap_rel_drop'].max():.0f} %")
    base0 = lambda: to()[(to().model == "R1 s0") & to().mitigation.str.startswith("none")].iloc[0]  # noqa: E731
    put("fair_f1", lambda: f"{f3(base0()['macro_f1'])} to {f3(tor()[tor().model == 'R1 s0'].iloc[0]['macro_f1'])}")
    nz = lambda: pd.read_csv(fin / "noise_aug.csv")  # noqa: E731
    p84 = lambda s: nz()[nz().model == f"R7 s{s} vs R1 s{s}"].iloc[0]  # noqa: E731
    put("noise_seeds", lambda: f"{m(p84(0)['noisy_delta'])}, {m(p84(1)['noisy_delta'])} and {m(p84(2)['noisy_delta'])}")
    npool = lambda: nz()[nz().subset == "P8.4 pooled"].iloc[0]  # noqa: E731
    put("noise_pool", lambda: m(npool()["mean_noisy_gain"]))
    put("noise_pool_ci", lambda: f"{m(npool()['gain_ci_low'])} to {m(npool()['gain_ci_high'], plus=False)}")
    sub = lambda name: nz()[nz().subset == name]  # noqa: E731
    put("noise_drift_n", lambda: f"n = {int(sub('drift')['n'].iloc[0])}")
    put(
        "noise_static",
        lambda: (
            f"n = {int(sub('static')['n'].iloc[0])}; "
            f"{rng(sub('static')[sub('static').model.str.startswith('R7')]['macro_auroc'], f3)} for R7 against "
            f"{rng(sub('static')[sub('static').model.str.startswith('R1')]['macro_auroc'], f3)} for R1"
        ),
    )
    put("noise_burst_n", lambda: f"n = {int(sub('burst')['n'].iloc[0])}")
    cf = lambda: pd.read_csv(fin / "conformal.csv").iloc[0]  # noqa: E731
    put("cal_ece", lambda: f"{f3(cf()['ece_before'])} to {f3(cf()['ece_after'])}")
    put("cal_classes", lambda: WORDS[int(cf()["classes_ece_improved"])])
    put("cal_recall", lambda: f3(cf()["empirical_recall"]))
    put("cal_size", lambda: f2(cf()["mean_set_size"]))
    put("cal_sex", lambda: f"{f2(cf()['set_size_F'])} vs {f2(cf()['set_size_M'])}")


# --------------------------------------------------------------------------------------------- claims
def claims(F: Final) -> list[tuple[str, str, str]]:
    """(claim written on development numbers, development value, fold-10 value): listed when they differ."""
    out = []

    def chk(text, dev, fn):
        try:
            got = fn()
        except Exception as e:  # noqa: BLE001
            got = f"not computable ({type(e).__name__}: {e})"
        if str(got) != str(dev):
            out.append((text, str(dev), str(got)))

    vv = F.verd
    sel = lambda key, val: sorted(x for x in NON_CTRL if vv.get(x, {}).get(key) == val)  # noqa: E731
    chk("no method passes P2.1", [], lambda: sel("P2.1", "pass"))
    chk("P3.3 faithful set", ["ig_normbeat", "occlusion", "saliency", "smoothgrad"], lambda: sel("P3.3", "faithful"))
    chk("P3.3 partially faithful (non-control)", ["gradcam1d"], lambda: sel("P3.3", "partially"))
    chk("edge control P3.3", "partially", lambda: vv.get("edge", {}).get("P3.3"))
    chk("P3.6 fails (R1 s0)", ["ig_zero"], lambda: sel("P3.6", "fail"))
    chk(
        "P5.2 stable set (seeds 0-4)",
        ["ig_lowpass", "occlusion", "saliency", "smoothgrad"],
        lambda: sel("P5.2", "stable"),
    )
    chk(
        "P4.1 robust for every non-control method",
        True,
        lambda: all(vv.get(x, {}).get("P4.1") == "robust" for x in NON_CTRL),
    )

    def p41_groups_separate():
        t = pd.read_csv(F.res / "xai_eval_m14" / R1 / TEST_PROBE / "p41_vs_input.csv").set_index("method")
        return bool(t.loc[LOW_SENS, "ratio_to_input"].max() < t.loc[HIGH_SENS, "ratio_to_input"].min())

    chk("D-045: occlusion / Grad-CAM-1D / IG below SmoothGrad / IxG / Saliency", True, p41_groups_separate)
    chk(
        "P4.2 amplitude flag",
        ["ig_zero"],
        lambda: sorted(x for x in NON_CTRL if vv.get(x, {}).get("P4.2_amplitude_tracking")),
    )
    chk("P2.2 pass against R4", ["gradcam1d"], lambda: sel("P2.2", "pass"))

    def flips():
        vb = json.loads((F.r4b / "verdicts.json").read_text())["verdicts"]
        return sum(vv.get(x, {}).get("P2.2") != vb.get(x, {}).get("P2.2") for x in NON_CTRL)

    chk("P2.2 verdicts that change against R4b", 4, flips)
    chk(
        "random map plausible (P6.1)",
        ["CLBBB", "IMI", "LAFB"],
        lambda: sorted(c for c, ok in vv["random"]["P6.1"].items() if ok),
    )
    rel = lambda: json.loads((F.final / "reliance.json").read_text())  # noqa: E731
    chk("P7.1 pooled", False, lambda: rel()["P7"]["P7.1_valid"])
    lab = t2_labels(F)
    chk("T2: methods labelled trustworthy", [], lambda: sorted(x for x, lb in lab.items() if lb == "trustworthy"))
    chk(
        "T2: methods labelled use with caution",
        ["gradcam1d"],
        lambda: sorted(x for x, lb in lab.items() if lb == "use_with_caution"),
    )
    roar = lambda: pd.read_csv(F.final / "lead_reduction_roar.csv")  # noqa: E731
    kar = lambda: pd.read_csv(F.final / "lead_reduction_kar.csv")  # noqa: E731
    chk(
        "ROAR: XAI beats random at some k",
        False,
        lambda: bool(roar()["P8.1_xai_beats_random"].fillna(False).astype(bool).any()),
    )
    chk(
        "KAR: XAI beats random at some k",
        False,
        lambda: bool(kar()["P8.1_xai_beats_random"].fillna(False).astype(bool).any()),
    )
    chk("P8.2 equivalence holds", True, lambda: bool(roar()[roar().k == 8]["P8.2_equivalent"].iloc[0]))
    fr = lambda: pd.read_csv(F.final / "fairness_reweight.csv")  # noqa: E731
    chk("P8.3 (R6) pooled success", False, lambda: bool(fr()["P8.3_success_pooled_D033"].dropna().iloc[0]))
    to = lambda: pd.read_csv(F.final / "fairness_threshold_optimizer.csv")  # noqa: E731
    chk(
        "ThresholdOptimizer P8.3 per seed (dev: all True, in-sample)",
        [True, True, True],
        lambda: [bool(x) for x in to()[to().mitigation.str.startswith("ThresholdOptimizer")]["P8.3_success_this_seed"]],
    )
    nz = lambda: pd.read_csv(F.final / "noise_aug.csv")  # noqa: E731
    chk("P8.4 pooled success", False, lambda: bool(nz()["P8.4_success_pooled_D033"].dropna().iloc[0]))
    cf = lambda: pd.read_csv(F.final / "conformal.csv").iloc[0]  # noqa: E731
    chk("P8.5 pass", True, lambda: bool(cf()["P8.5_pass"]))
    chk("P8.6 pass", True, lambda: bool(cf()["P8.6_pass"]))
    pfi = lambda: pd.read_csv(F.final / "pfi.csv")  # noqa: E731

    def top_unit(c):
        g = pfi()[(pfi().unit_type == "group") & (pfi()["class"] == c)]
        return g.sort_values("delta_auroc_mean").iloc[-1]["unit"]

    for c in ("NORM", "MI", "STTC", "CD"):
        chk(f"PFI: limb group is the largest drop for {c}", "limb", lambda c=c: top_unit(c))
    chk("PFI: V5 is the largest drop for HYP", "V5", lambda: top_unit("HYP"))
    return out


def manual_lines(md: str) -> list[str]:
    """Sentences that still need a human edit in Results / Actions / Discussion."""
    body = md[md.index("# Results") :]
    pat = re.compile(r"val_a|in-sample|development|\[FINAL\]|\[DEV|MISSING")
    return [f"{i}: {ln.strip()}" for i, ln in enumerate(body.splitlines(), 1) if pat.search(ln)]


def strip_dev_tags(md: str) -> str:
    return re.sub(
        r" ?\[DEV(?:, |; )?[^\]]*\]",
        lambda m: " [" + m.group(0).split(",", 1)[1].strip(" ]") + "]" if "," in m.group(0) else "",
        md,
    )


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    tpl, vdev = REPORT / "main.template.md", REPORT / "values_dev.json"
    if cmd == "build":
        t, v = build((REPORT / "main.md").read_text())
        tpl.write_text(t)
        vdev.write_text(json.dumps(v, indent=1, ensure_ascii=False) + "\n")
        print(f"[report_fill] {tpl} with {len(v)} keys; {vdev}")
    elif cmd == "dev":
        out = render(tpl.read_text(), json.loads(vdev.read_text()))
        same = out == (REPORT / "main.md").read_text()
        print(f"[report_fill] development render {'equals' if same else 'DIFFERS FROM'} report/main.md")
        sys.exit(0 if same else 1)
    elif cmd == "final":
        F = Final()
        v, err = final_values(F)
        (REPORT / "values_final.json").write_text(json.dumps(v, indent=1, ensure_ascii=False) + "\n")
        md = strip_dev_tags(render(tpl.read_text(), v))
        (REPORT / "main.md").write_text(md)
        lines = ["# Report fill: what is left", "", f"Keys filled: {len(v)} of {len(SPECS)}.", "", "## Missing keys"]
        lines += [f"- {k}: {e}" for k, e in err.items()] or ["- none"]
        lines += ["", "## Claims written on development numbers that change on fold 10"]
        lines += [f"- {t}: development {d} -> fold 10 {f}" for t, d, f in claims(F)] or ["- none"]
        lines += ["", "## Sentences to edit by hand (val_a / in-sample / development / markers)"]
        lines += [f"- {ln}" for ln in manual_lines(md)] or ["- none"]
        (REPORT / "fill_report.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
