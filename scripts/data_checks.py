"""Day-1 data checks (SPEC §2.2): measure lead order, sex coding, limb identities, subclasses, ECGDeli fiducials,
quality free text and PTB-XL+ features, and write every key to results/checks/data_checks.json.

Nothing here is assumed: lead order is read from ``sig_name``, sex coding from value counts, the fiducial rate from the
annotation header. Signal, label, quality-text and feature-missingness statistics use folds 1-8 only; the sex counts,
fiducial coverage and feature-file id coverage read all folds but no labels (fold 10 labels are never read).
"""

import collections
import datetime as dt
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb

from ecgxai.data import RAW_PTBXL, RAW_PTBXL_PLUS, REPO_ROOT, lead_permutation, read_raw_record
from ecgxai.leads import DERIVED, LEADS, LIMB, derive_limb, limb_residual_uv

OUT = REPO_ROOT / "results" / "checks" / "data_checks.json"
OUT_MISSINGNESS = OUT.with_name("unig_missingness.csv")
TRAIN_FOLDS = tuple(range(1, 9))
SEED = 0
N_SIG_NAME = 100  # records read for sig_name_order (same sample as tests/data/test_lead_order.py)
N_QUALITY_EXAMPLES = 30
N_FIDUCIAL_LEAD_SAMPLE = 500  # records whose 12 per-lead fiducial files are inventoried
QUALITY_COLS = ("baseline_drift", "static_noise", "burst_noise", "electrodes_problems")
QUALITY_REF_COLS = ("extra_beats", "pacemaker")
FEATURE_FILES = ("unig_features.csv", "12sl_features.csv", "ecgdeli_features.csv", "feature_description.csv")
FIDUCIAL_DIR = RAW_PTBXL_PLUS / "fiducial_points" / "ecgdeli"
# a lead token: I, II, III, aVR/aVL/aVF (any case), V1-V6 (also "v2,3"); "alles" (German "all") is counted separately
LEAD_TOKEN = re.compile(r"(?<![a-z])(iii|ii|i|avr|avl|avf|v[1-6])(?![a-z0-9])")
ALL_TOKEN = re.compile(r"\balles\b")
WAVE_EVENTS = {
    "P": ("p-wave onset", "p-wave offset"),
    "QRS": ("QRS onset", "QRS offset"),
    "T": ("t-wave onset", "t-wave offset"),
}


def sample_train_records(meta: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """Deterministic sample of ``n`` records from folds 1-8, sorted by ecg_id.

    Parameters
    ----------
    meta : pd.DataFrame
        ``ptbxl_database.csv`` with columns ``ecg_id``, ``strat_fold``, ``filename_lr``.
    n : int
        Number of records.
    seed : int
        Sampling seed.

    Returns
    -------
    pd.DataFrame
        ``n`` rows of ``meta``.
    """
    train = meta[meta["strat_fold"].isin(TRAIN_FOLDS)]
    return train.sample(n=n, random_state=seed).sort_values("ecg_id")


def check_sig_name(meta: pd.DataFrame) -> dict:
    sample = sample_train_records(meta, N_SIG_NAME)
    orders: collections.Counter[tuple[str, ...]] = collections.Counter()
    for fn in sample["filename_lr"]:
        orders[tuple(wfdb.rdheader(str(RAW_PTBXL / fn)).sig_name)] += 1
    first = next(iter(orders))
    return {
        "n_records": len(sample),
        "ecg_ids": sample["ecg_id"].tolist(),
        "orders": [{"sig_name": list(k), "count": v} for k, v in orders.items()],
        "all_identical": len(orders) == 1,
        "permutation_to_LEADS": lead_permutation(first),
        "LEADS": list(LEADS),
        "rule": "code reorders to LEADS by case-insensitive name (ecgxai.data.lead_permutation), never by index",
    }


def check_sex(meta: pd.DataFrame) -> dict:
    counts = meta["sex"].value_counts(dropna=False).sort_index()
    frac = counts / counts.sum()
    male_value = int(frac.idxmax())
    return {
        "counts": {str(k): int(v) for k, v in counts.items()},
        "fractions": {str(k): round(float(v), 4) for k, v in frac.items()},
        "male_value": male_value,
        "rule": "PTB-XL is ~52 % male: the majority value is taken as male (measured, not assumed)",
    }


def check_limb_identity(meta: pd.DataFrame) -> dict:
    train = meta[meta["strat_fold"].isin(TRAIN_FOLDS)]
    sq_sum = dict.fromkeys(DERIVED, 0.0)
    n_samples = 0
    abs_res: dict[str, list[np.ndarray]] = {lead: [] for lead in DERIVED}
    rec_rms: dict[str, list[float]] = {lead: [] for lead in DERIVED}
    for fn in train["filename_lr"]:
        x, _ = read_raw_record(fn)
        limb = derive_limb(torch.from_numpy(x[LEADS.index("I")]), torch.from_numpy(x[LEADS.index("II")])).numpy()
        for lead in DERIVED:
            r_uv = (x[LEADS.index(lead)] - limb[LIMB.index(lead)]) * 1000.0
            sq_sum[lead] += float(np.sum(r_uv**2))
            abs_res[lead].append(np.abs(r_uv).astype(np.float32))
        n_samples += x.shape[-1]
        for lead, v in limb_residual_uv(x[None]).items():
            rec_rms[lead].append(float(v[0]))
    identities = {"III": "III-(II-I)", "aVR": "aVR+(I+II)/2", "aVL": "aVL-(I-II/2)", "aVF": "aVF-(II-I/2)"}
    out: dict = {
        "n_records": len(train),
        "folds": list(TRAIN_FOLDS),
        "definitions": {
            "rms_uv": "sqrt(mean of residual^2 pooled over all samples of all records)",
            "p99_uv": "99th percentile of |residual| pooled over all samples",
            "p99_record_rms_uv": "99th percentile over records of the per-record RMS (ecgxai.leads.limb_residual_uv)",
            "hold": "rms_uv <= 5 and p99_uv <= 20",
        },
        "identities": {},
    }
    for lead in DERIVED:
        pooled = np.concatenate(abs_res[lead])
        rms = float(np.sqrt(sq_sum[lead] / n_samples))
        p99 = float(np.percentile(pooled, 99))
        out["identities"][identities[lead]] = {
            "rms_uv": round(rms, 3),
            "p99_uv": round(p99, 3),
            "max_uv": round(float(pooled.max()), 3),
            "p99_record_rms_uv": round(float(np.percentile(rec_rms[lead], 99)), 3),
            "hold": bool(rms <= 5 and p99 <= 20),
        }
    worst = np.max(np.stack([rec_rms[lead] for lead in DERIVED]), axis=0)  # (n_records,) worst identity per record
    order = np.argsort(-worst)
    out["records_rms_gt_20uv"] = {
        "n": int((worst > 20).sum()),
        "top10": [
            {
                "ecg_id": int(train["ecg_id"].iloc[k]),
                "fold": int(train["strat_fold"].iloc[k]),
                "rms_uv": round(float(worst[k]), 1),
            }
            for k in order[:10]
        ],
        "note": "worst identity per record; candidates for a quality flag in M2 (informational)",
    }
    out["hold_all"] = all(v["hold"] for v in out["identities"].values())
    return out


def check_subclasses(meta: pd.DataFrame, scp: pd.DataFrame) -> dict:
    diag = scp[scp["diagnostic"] == 1]
    members = {str(k): sorted(g.index.tolist()) for k, g in diag.groupby("diagnostic_subclass")}
    code_to_sub = diag["diagnostic_subclass"].to_dict()
    code_to_class = diag["diagnostic_class"].to_dict()
    train = meta[meta["strat_fold"].isin(TRAIN_FOLDS)]
    any_lik: collections.Counter[str] = collections.Counter()
    full_lik: collections.Counter[str] = collections.Counter()
    for codes in train["scp_codes"]:
        d = parse_scp_codes(codes)
        any_lik.update({code_to_sub[c] for c in d if c in code_to_sub})
        full_lik.update({code_to_sub[c] for c in d if c in code_to_sub and d[c] == 100.0})
    return {
        "n_subclasses": len(members),
        "subclasses": sorted(members),
        "members": members,
        "superclass": {s: sorted({code_to_class[c] for c in m}) for s, m in members.items()},
        "counts_folds_1_8_any_likelihood": {s: int(any_lik[s]) for s in sorted(members)},
        "counts_folds_1_8_likelihood_100": {s: int(full_lik[s]) for s in sorted(members)},
        "asmi_subclass": code_to_sub.get("ASMI"),
        "asmi_in_ami": code_to_sub.get("ASMI") == "AMI",
    }


def parse_scp_codes(s: str) -> dict[str, float]:
    """Parse a ``scp_codes`` cell (a Python dict literal of code -> likelihood) without ``eval``."""
    out: dict[str, float] = {}
    for code, lik in re.findall(r"'([^']+)':\s*([0-9.]+)", s):
        out[code] = float(lik)
    return out


def _fid_path(ecg_id: int, kind: str) -> Path:
    return FIDUCIAL_DIR / f"{(ecg_id // 1000) * 1000:05d}" / f"{ecg_id:05d}_points_{kind}"


def check_fiducials(meta: pd.DataFrame) -> dict:
    ids = meta["ecg_id"].tolist()
    found = sorted({p.name.split("_points_")[1].removesuffix(".atr") for p in (FIDUCIAL_DIR / "00000").glob("*.atr")})
    rates: collections.Counter[int] = collections.Counter()
    symbols: collections.Counter[str] = collections.Counter()
    aux: collections.Counter[str] = collections.Counter()
    has = {w: 0 for w in WAVE_EVENTS}
    max_sample = 0
    missing = []
    for ecg_id in ids:
        p = _fid_path(ecg_id, "global")
        if not p.with_suffix(".atr").exists():
            missing.append(ecg_id)
            continue
        ann = wfdb.rdann(str(p), "atr")
        rates[int(ann.fs)] += 1
        symbols.update(ann.symbol)
        notes = collections.Counter(ann.aux_note)
        aux.update(notes)
        max_sample = max(max_sample, int(ann.sample.max()) if len(ann.sample) else 0)
        for w, (on, off) in WAVE_EVENTS.items():
            has[w] += int(notes[on] > 0 and notes[off] > 0)
    n_ok = len(ids) - len(missing)
    rng = np.random.default_rng(SEED)
    present = [i for i in ids if i not in set(missing)]
    lead_sample = sorted(rng.choice(present, size=N_FIDUCIAL_LEAD_SAMPLE, replace=False).tolist())
    lead_has = {w: 0 for w in WAVE_EVENTS}
    lead_files = 0
    lead_rate_set: set[int] = set()
    for ecg_id in lead_sample:
        for lead in LEADS:
            p = _fid_path(ecg_id, f"lead_{lead}")
            if not p.with_suffix(".atr").exists():
                continue
            ann = wfdb.rdann(str(p), "atr")
            lead_files += 1
            lead_rate_set.add(int(ann.fs))
            notes = collections.Counter(ann.aux_note)
            for w, (on, off) in WAVE_EVENTS.items():
                lead_has[w] += int(notes[on] > 0 and notes[off] > 0)
    rate = rates.most_common(1)[0][0] if rates else None
    return {
        "directory": str(FIDUCIAL_DIR.relative_to(REPO_ROOT)),
        "file_pattern": "fiducial_points/ecgdeli/<NNNNN>/<ecg_id:05d>_points_{global|lead_<LEAD>}.atr",
        "kinds_found_in_00000": found,
        "n_records": len(ids),
        "n_with_global": n_ok,
        "missing_global_ecg_ids": missing,
        "sampling_rate_hz_counts": {str(k): v for k, v in rates.items()},
        "max_sample_index": max_sample,
        "index_divisor_to_100hz": (rate // 100) if rate else None,
        "symbols": dict(symbols),
        "aux_note_counts": dict(aux.most_common()),
        "encoding": "symbol is a placeholder; the event type is in aux_note",
        "pct_records_with_on_off_global": {w: round(100 * has[w] / n_ok, 2) for w in WAVE_EVENTS},
        "per_lead_sample": {
            "n_records": len(lead_sample),
            "n_files": lead_files,
            "rates_hz": sorted(lead_rate_set),
            "pct_files_with_on_off": {w: round(100 * lead_has[w] / max(lead_files, 1), 2) for w in WAVE_EVENTS},
        },
    }


def check_quality_text(meta: pd.DataFrame) -> dict:
    out: dict = {"rows": "folds 1-8", "lead_regex": LEAD_TOKEN.pattern, "all_regex": ALL_TOKEN.pattern, "columns": {}}
    for col in QUALITY_COLS + QUALITY_REF_COLS:
        s = meta.loc[meta["strat_fold"].isin(TRAIN_FOLDS), col].dropna().astype(str)
        low = s.str.lower()
        names_lead = low.map(lambda t: bool(LEAD_TOKEN.search(t)))
        names_all = low.map(lambda t: bool(ALL_TOKEN.search(t)))
        n = len(s)
        ex = s.sample(n=min(N_QUALITY_EXAMPLES, n), random_state=SEED).tolist() if n else []
        out["columns"][col] = {
            "n_nonnull": n,
            "examples": ex,
            "frac_naming_specific_leads": round(float(names_lead.mean()), 4) if n else None,
            "frac_all_leads": round(float(names_all.mean()), 4) if n else None,
            "frac_neither": round(float((~names_lead & ~names_all).mean()), 4) if n else None,
            "reference_only": col in QUALITY_REF_COLS,
        }
    return out


def check_features(meta: pd.DataFrame) -> dict:
    feat_dir = RAW_PTBXL_PLUS / "features"
    out: dict = {"directory": str(feat_dir.relative_to(REPO_ROOT)), "files": {}}
    ids = set(meta["ecg_id"])
    for name in FEATURE_FILES:
        df = pd.read_csv(feat_dir / name, low_memory=False)
        info: dict = {"rows": len(df), "columns": df.shape[1]}
        if "ecg_id" in df.columns:
            info["frac_ptbxl_ids_present"] = round(len(ids & set(df["ecg_id"])) / len(ids), 4)
        if name == "unig_features.csv":
            train_ids = set(meta.loc[meta["strat_fold"].isin(TRAIN_FOLDS), "ecg_id"])
            miss = df[df["ecg_id"].isin(train_ids)].drop(columns=["ecg_id"]).isna().mean()
            info["missingness_rows"] = "folds 1-8 only (any drop list or imputer must still be refitted on train ids)"
            OUT_MISSINGNESS.parent.mkdir(parents=True, exist_ok=True)
            miss.rename("missing_frac").to_csv(OUT_MISSINGNESS, index_label="column")
            info["missingness"] = {
                "n_feature_columns": len(miss),
                "mean": round(float(miss.mean()), 4),
                "median": round(float(miss.median()), 4),
                "n_cols_0pct": int((miss == 0).sum()),
                "n_cols_gt_5pct": int((miss > 0.05).sum()),
                "n_cols_gt_50pct": int((miss > 0.5).sum()),
                "n_cols_gt_90pct": int((miss > 0.9).sum()),
                "cols_gt_50pct": sorted(miss[miss > 0.5].index.tolist()),
                "per_column_csv": str(OUT_MISSINGNESS.relative_to(REPO_ROOT)),
            }
        out["files"][name] = info
    return out


def main() -> None:
    meta = pd.read_csv(RAW_PTBXL / "ptbxl_database.csv")
    scp = pd.read_csv(RAW_PTBXL / "scp_statements.csv", index_col=0)
    dirty = bool(
        subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=REPO_ROOT).stdout.strip()
    )
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO_ROOT).stdout.strip()
    sums = {
        name: subprocess.run(
            ["sha256sum", str(root / "SHA256SUMS.txt")], capture_output=True, text=True
        ).stdout.split()[0]
        for name, root in (("ptbxl_1.0.3", RAW_PTBXL), ("ptbxl_plus_1.0.1", RAW_PTBXL_PLUS))
    }
    result = {
        "meta": {
            "date": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "git_commit": commit,
            "dirty": dirty,
            "wfdb_version": wfdb.__version__,
            "datasets": {
                "ptbxl": str(RAW_PTBXL.relative_to(REPO_ROOT)),
                "ptbxl_plus": str(RAW_PTBXL_PLUS.relative_to(REPO_ROOT)),
            },
            "sha256sums_txt": sums,
            "n_records_total": len(meta),
            "seed": SEED,
            "train_folds": list(TRAIN_FOLDS),
        }
    }
    steps = (
        ("sig_name_order", lambda: check_sig_name(meta)),
        ("sex_coding", lambda: check_sex(meta)),
        ("limb_identity_uv", lambda: check_limb_identity(meta)),
        ("subclasses", lambda: check_subclasses(meta, scp)),
        ("fiducials", lambda: check_fiducials(meta)),
        ("quality_text", lambda: check_quality_text(meta)),
        ("features", lambda: check_features(meta)),
    )
    for key, fn in steps:
        print(f"[data_checks] {key} ...", flush=True)
        result[key] = fn()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(f"[data_checks] wrote {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
