"""Gate G2 (M5): grid cost estimate in CPU hours and the M5 cut rule, applied in its fixed order.

Inputs are the measured seconds per epoch (pilot for resnet1d_wang, one timed epoch for xresnet1d50) and the per-batch
ratios of scripts/time_batches.py for variants that differ by more than 10 %.
"""

import argparse
import json

BUDGET_H = 48.0
CUT_ORDER = [  # MILESTONES M5, fixed before any grid result
    ("1 level 2: R8 and R10", lambda r: r["grid"] in ("R8", "R10")),
    ("2 R2 s1-2", lambda r: r["grid"] == "R2" and r["seed"] > 0),
    ("3 R3 s1-2", lambda r: r["grid"] == "R3" and r["seed"] > 0),
    ("4 R9 rho 0.5 and R9 seed 1", lambda r: r["grid"] == "R9" and (r["rho"] == 0.5 or r["seed"] == 1)),
    ("5 R6 and R7 down to 1 seed", lambda r: r["grid"] in ("R6", "R7") and r["seed"] > 0),
    ("6 R5 random subsets down to 1 per k", lambda r: r["grid"] == "R5" and r.get("random_idx") == 2),
]


def runs(s_res: float, s_xres: float, ratio_small_leads: float, epochs: int, epochs_r4: int) -> list[dict]:
    res = epochs * s_res / 3600
    out = [{"grid": "R1", "seed": s, "h": res} for s in range(5)]
    out += [{"grid": "R2", "seed": s, "h": res} for s in range(3)]  # subdiag within 10 % of R1
    out += [{"grid": "R3", "seed": s, "h": epochs * s_xres / 3600} for s in range(3)]
    out += [{"grid": "R4", "seed": 0, "h": epochs_r4 * s_res / 3600}]
    small = res * ratio_small_leads  # k <= 3 inputs measured >10 % faster
    out += [{"grid": "R5", "seed": 0, "tag": f"clin_k{k}", "h": small} for k in (1, 2, 3)]
    for k in (1, 2, 3, 6):
        out += [
            {"grid": "R5", "seed": 0, "tag": f"rand_k{k}_{j}", "random_idx": j, "h": small if k <= 3 else res}
            for j in (1, 2)
        ]
        out += [{"grid": "R5", "seed": 0, "tag": f"xai_k{k}", "h": small if k <= 3 else res}]
    out += [{"grid": "R5", "seed": 0, "tag": "k8", "h": res}]
    out += [{"grid": g, "seed": s, "h": res} for g in ("R6", "R7", "R8") for s in range(3)]
    out += [{"grid": "R9", "seed": s, "rho": rho, "h": res} for rho in (0.0, 0.5, 0.9) for s in range(2)]
    out += [{"grid": "R10", "seed": s, "tag": t, "h": res} for t in ("xai", "random") for s in range(2)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--s-res", type=float, required=True, help="resnet1d_wang s/epoch (pilot mean)")
    ap.add_argument("--s-xres", type=float, required=True, help="xresnet1d50 s/epoch (timed epoch)")
    ap.add_argument("--ratio-small-leads", type=float, required=True)
    ap.add_argument("--epochs", type=int, required=True, help="expected epochs per early-stopped run")
    ap.add_argument("--epochs-r4", type=int, required=True)
    a = ap.parse_args()
    queue = runs(a.s_res, a.s_xres, a.ratio_small_leads, a.epochs, a.epochs_r4)

    def per_grid(q):
        g: dict[str, float] = {}
        for r in q:
            g[r["grid"]] = round(g.get(r["grid"], 0) + r["h"], 2)
        return g

    report = {
        "inputs": vars(a),
        "budget_h": BUDGET_H,
        "before": {
            "per_grid_h": per_grid(queue),
            "total_h": round(sum(r["h"] for r in queue), 2),
            "n_runs": len(queue),
        },
        "cuts": [],
    }
    for name, pred in CUT_ORDER:
        if sum(r["h"] for r in queue) <= BUDGET_H:
            break
        removed = [r for r in queue if pred(r)]
        queue = [r for r in queue if not pred(r)]
        report["cuts"].append(
            {
                "step": name,
                "runs_removed": len(removed),
                "hours_removed": round(sum(r["h"] for r in removed), 2),
                "total_after_h": round(sum(r["h"] for r in queue), 2),
            }
        )
    total = sum(r["h"] for r in queue)
    report["after"] = {
        "per_grid_h": per_grid(queue),
        "total_h": round(total, 2),
        "n_runs": len(queue),
        "fits_budget": total <= BUDGET_H,
    }
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
