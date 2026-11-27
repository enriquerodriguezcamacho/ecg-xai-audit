"""EXPLORATORY, not pre-registered (D-051): KAR (no retraining) over all 56 three-lead subsets of the 8 independent
leads on fold 10, R1 seed 0.

uv run python scripts/posthoc_kar_triplets.py

For each subset, the independent leads not kept are replaced by their train mean and the derived limb leads are
regenerated (``ecgxai.perturb.replace_u``, strategy "mean", the same input as the pre-registered KAR of the frozen
evaluation); the frozen model's macro AUROC is computed against the fold-10 labels stored with its frozen predictions
(results/final/preds). Writes results/posthoc/kar_triplets.csv (one row per subset: leads, number of limb leads, macro
AUROC, rank, percentile) and kar_triplets_summary.csv (the XAI / clinical subset {I, II, V2} and the distribution by
number of limb leads). Point estimates only; P8.1 is unchanged. Refuses to run unless the unlock flag and
results/final exist.
"""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta, load_signals, rows_of
from ecgxai.eval.metrics import macro_auroc
from ecgxai.leads import INDEPENDENT
from ecgxai.models.io import load_run
from ecgxai.perturb import replace_u
from ecgxai.utils import seed_everything

RES = REPO_ROOT / "results"
RUN = "resnet1d_wang_superdiag_s0_597f401"
XAI = ("I", "II", "V2")
LIMB_INDEPENDENT = ("I", "II")


def check_gate(res: Path = RES) -> None:
    if not (res / "FINAL_EVAL_UNLOCKED").is_file() or not (res / "final" / "MANIFEST.json").is_file():
        raise SystemExit("only after the unlock and once results/final exists (D-051)")


def kar_input(x: torch.Tensor, keep: tuple[str, ...], mu: torch.Tensor) -> torch.Tensor:
    """(N, 12, T) mV with every independent lead not in ``keep`` replaced by its train mean ``mu`` (12,) mV."""
    mask = torch.zeros(x.shape[0], len(INDEPENDENT), x.shape[-1], dtype=torch.bool)
    for i, lead in enumerate(INDEPENDENT):
        if lead not in keep:
            mask[:, i] = True
    return replace_u(x, mask, "mean", train_mean_mv=mu)


def summarise(table: pd.DataFrame, target: tuple[str, ...] = XAI) -> pd.DataFrame:
    """Rows: the target subset (AUROC, rank, percentile) and, per number of limb leads, n / min / median / max."""
    key = ",".join(target)
    t = table.set_index("leads").loc[key]
    rows = [{"group": f"subset {key}", "n": 1, "min": t.macro_auroc, "median": t.macro_auroc, "max": t.macro_auroc,
             "rank": int(t["rank"]), "percentile": float(t.percentile)}]  # fmt: skip
    for k, d in table.groupby("n_limb"):
        a = d["macro_auroc"]
        rows.append({"group": f"{k} limb leads", "n": len(d), "min": a.min(), "median": a.median(), "max": a.max()})
    return pd.DataFrame(rows)


def rank_table(leads: list[tuple[str, ...]], auroc: list[float]) -> pd.DataFrame:
    """One row per subset with its rank (1 = best) and percentile (share of subsets with a lower or equal AUROC)."""
    a = np.asarray(auroc, float)
    return pd.DataFrame(
        {
            "leads": [",".join(c) for c in leads],
            "n_limb": [sum(lead in LIMB_INDEPENDENT for lead in c) for c in leads],
            "macro_auroc": a,
            "rank": (-a).argsort().argsort() + 1,
            "percentile": [100.0 * float(np.mean(a <= v)) for v in a],
        }
    )


@torch.no_grad()
def main() -> None:
    check_gate()
    seed_everything(0)
    z = np.load(RES / "final" / "preds" / f"{RUN}.npz")
    ids, y = z["ids"], z["y"].astype(int)
    model, _ = load_run(RUN)
    mu = model.mu[:, 0].detach()
    x = torch.from_numpy(np.asarray(load_signals()[rows_of(load_meta(), ids)], dtype=np.float32))
    subsets = list(itertools.combinations(INDEPENDENT, 3))
    aurocs = []
    for c in subsets:
        logits = torch.cat([model(kar_input(x[k : k + 256], c, mu)) for k in range(0, len(x), 256)]).numpy()
        aurocs.append(macro_auroc(y, 1 / (1 + np.exp(-logits))))
        print(f"[kar_triplets] {','.join(c)}: {aurocs[-1]:.4f}", flush=True)
    table = rank_table(subsets, aurocs)
    (RES / "posthoc").mkdir(exist_ok=True)
    table.to_csv(RES / "posthoc" / "kar_triplets.csv", index=False)
    s = summarise(table)
    s.to_csv(RES / "posthoc" / "kar_triplets_summary.csv", index=False)
    print(s.round(4).to_string(index=False))
    print("[posthoc_kar_triplets] -> results/posthoc/kar_triplets.csv, kar_triplets_summary.csv (exploratory, D-051)")


if __name__ == "__main__":
    main()
