"""EXPLORATORY, not pre-registered (D-048): does the IG-low-pass explanation of R1 seed 0 distribute its relevance
differently for women and men on the fold-10 probe set?

uv run python scripts/posthoc_expl_by_sex.py --split <fold-10 probe split name> [--method ig_lowpass]

Reads only the existing attribution store (results/xai/<run>/<method>/<split>.npz: group-time maps of the frozen
model for each record's probe class), the ECGDeli wave segments and the sex / patient columns of the metadata; no
label, prediction or metric of fold 10 is computed. For every record, the share of |A| in each lead group (7), each
wave (6) and each lead-group x wave cell (42) is computed (shares of a record sum to 1). The female - male difference
of the mean share is stratified by probe class (the mean over classes of the within-class difference, so the class
mix of each sex does not enter) with a patient-bootstrap 95 % CI and a two-sided bootstrap p-value (P0 settings);
p-values are Holm-adjusted within each level (groups, waves, cells). The same is reported per class at group level,
where n is about 25 per sex and per class. Refuses to run unless the unlock flag and results/final exist. Writes
results/posthoc/expl_by_sex_<split>.csv (IG-low-pass) or expl_by_sex_<method>_<split>.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta, load_segments
from ecgxai.data.segments import WAVES
from ecgxai.eval.bootstrap import _resamples
from ecgxai.leads import GROUPS
from ecgxai.xai_eval.criteria import load_prereg

RES = REPO_ROOT / "results"
RUN = "resnet1d_wang_superdiag_s0_597f401"
SEXES = ("female", "male")


def check_gate(res: Path = RES) -> None:
    if not (res / "FINAL_EVAL_UNLOCKED").is_file() or not (res / "final" / "MANIFEST.json").is_file():
        raise SystemExit("only after the unlock and once results/final exists (D-048)")


def shares(group_time: np.ndarray, seg: np.ndarray) -> dict[str, np.ndarray]:
    """Per-record shares of |A|.

    Parameters
    ----------
    group_time : (N, 7, T) attribution per lead group.
    seg : (N, 6, T) boolean wave masks.

    Returns
    -------
    {"group": (N, 7), "wave": (N, 6), "cell": (N, 7, 6)}; a record with an all-zero map gives NaN.
    """
    a = np.abs(group_time.astype(np.float64))
    tot = a.sum(axis=(1, 2))
    tot = np.where(tot > 0, tot, np.nan)
    cell = np.einsum("ngt,nwt->ngw", a, seg.astype(np.float64)) / tot[:, None, None]
    return {"group": a.sum(-1) / tot[:, None], "wave": cell.sum(1), "cell": cell}


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values (same order as ``p``)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def _strat_diff(v: np.ndarray, sex: np.ndarray, cls: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Mean over classes of mean_F - mean_M of v[idx] (v: (N, K)); classes missing a sex in idx are skipped."""
    out = []
    for c in np.unique(cls):
        f = idx[(cls[idx] == c) & (sex[idx] == "female")]
        m = idx[(cls[idx] == c) & (sex[idx] == "male")]
        if len(f) and len(m):
            out.append(np.nanmean(v[f], 0) - np.nanmean(v[m], 0))
    return np.mean(out, 0)


def compare(
    v: np.ndarray, units: list[str], sex: np.ndarray, cls: np.ndarray, patients: np.ndarray, n: int, seed: int
) -> pd.DataFrame:
    """Female - male difference of the mean of each column of ``v`` (N, K), stratified by ``cls``.

    Returns columns unit, share_F, share_M (class-averaged means), diff, ci_low, ci_high, p, p_holm, n_F, n_M.
    """
    strata = np.stack([(sex == s) & (cls == c) for s in SEXES for c in np.unique(cls)], 1).astype(int)
    point = _strat_diff(v, sex, cls, np.arange(len(sex)))
    boot = np.stack([_strat_diff(v, sex, cls, i) for i in _resamples(patients, strata, n, seed)])
    p = np.where(np.all(boot == 0, 0), 1.0, np.minimum(1.0, 2 * np.minimum((boot <= 0).mean(0), (boot >= 0).mean(0))))
    mean_by = {s: np.mean([np.nanmean(v[(sex == s) & (cls == c)], 0) for c in np.unique(cls)], 0) for s in SEXES}
    return pd.DataFrame(
        {
            "unit": units,
            "share_F": mean_by["female"],
            "share_M": mean_by["male"],
            "diff": point,
            "ci_low": np.quantile(boot, 0.025, 0),
            "ci_high": np.quantile(boot, 0.975, 0),
            "p": p,
            "p_holm": holm(p),
            "n_F": int((sex == "female").sum()),
            "n_M": int((sex == "male").sum()),
        }
    )


def analyse(
    group_time: np.ndarray, seg: np.ndarray, sex: np.ndarray, cls: np.ndarray, patients: np.ndarray, n: int, seed: int
) -> pd.DataFrame:
    """All-class (stratified) comparisons at group, wave and cell level, and per-class comparisons at group level."""
    s = shares(group_time, seg)
    cells = [f"{g}|{w}" for g in GROUPS for w in WAVES]
    parts = [
        compare(s["group"], list(GROUPS), sex, cls, patients, n, seed).assign(scope="all classes", level="group"),
        compare(s["wave"], list(WAVES), sex, cls, patients, n, seed).assign(scope="all classes", level="wave"),
        compare(s["cell"].reshape(len(sex), -1), cells, sex, cls, patients, n, seed).assign(
            scope="all classes", level="cell"
        ),
    ]
    for c in np.unique(cls):
        k = cls == c
        if min((sex[k] == "female").sum(), (sex[k] == "male").sum()) < 5:
            continue
        parts.append(
            compare(s["group"][k], list(GROUPS), sex[k], cls[k], patients[k], n, seed).assign(scope=c, level="group")
        )
    out = pd.concat(parts, ignore_index=True)
    return out[["scope", "level", *[c for c in out.columns if c not in ("scope", "level")]]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--method", default="ig_lowpass")
    a = ap.parse_args()
    check_gate()
    z = np.load(RES / "xai" / RUN / a.method / f"{a.split}.npz", allow_pickle=True)
    classes = [str(c) for c in z["classes"]]
    meta, segs = load_meta(), load_segments()
    ids = z["ids"]
    rows = meta.loc[ids, "row"].to_numpy()
    p0 = load_prereg()["P0"]
    out = analyse(
        np.asarray(z["group_time"]),
        np.asarray(segs["seg"][rows]),
        meta.loc[ids, "sex_label"].to_numpy(),
        np.array([classes[t] for t in z["targets"]]),
        meta.loc[ids, "patient_id"].to_numpy(),
        p0["bootstrap_n"],
        p0["bootstrap_seed"],
    )
    out.insert(0, "method", a.method)
    out.insert(0, "run", RUN)
    (RES / "posthoc").mkdir(exist_ok=True)
    f = (
        RES / "posthoc" / f"expl_by_sex_{a.split}.csv"
        if a.method == "ig_lowpass"
        else RES / "posthoc" / f"expl_by_sex_{a.method}_{a.split}.csv"
    )
    out.to_csv(f, index=False)
    with pd.option_context("display.width", 200):
        print(out[out["level"] != "cell"].round(4).to_string(index=False))
        cells = out[out["level"] == "cell"].sort_values("p")
        print(cells.head(6).round(4).to_string(index=False))
    print(f"[posthoc_expl_by_sex] -> {f.relative_to(REPO_ROOT)} (exploratory, D-048)")


if __name__ == "__main__":
    main()
