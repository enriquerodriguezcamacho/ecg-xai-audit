"""Compute and cache local explanations (SPEC §8) for one run on a probe split.

uv run python scripts/run_xai.py --run <run_id> --methods course,controls --split probe_val[,probe_val_sub]
probe_test* only for run_ids in results/frozen_models.yaml (M14).
"""

import argparse
import json
import time

import numpy as np
import torch

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta, load_segments, load_signals, rows_of
from ecgxai.data.probes import PROBE_PATH, probe_sha256
from ecgxai.models.io import load_run
from ecgxai.xai.base import XAIContext
from ecgxai.xai.context import train_stats
from ecgxai.xai.registry import EXPLAINERS, check_split_allowed, resolve_methods
from ecgxai.xai.store import AttributionStore

BATCH = 16
SEED = 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--methods", required=True)
    ap.add_argument("--split", required=True)
    args = ap.parse_args()
    if not PROBE_PATH.is_file():
        raise SystemExit("results/probe_ids.json does not exist yet (M2 open issue: LAFB decision)")
    probes = json.loads(PROBE_PATH.read_text())
    if probes["sha256"] != probe_sha256(probes):
        raise SystemExit("probe_ids.json hash mismatch")
    methods = resolve_methods(args.methods)
    model, classes = load_run(args.run)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    meta, sig, seg = load_meta(), load_signals(), load_segments()
    stats = train_stats()
    store = AttributionStore()
    for split in args.split.split(","):
        check_split_allowed(args.run, split)
        pairs = [(i, c) for i, c in probes[split] if c in classes]
        if not pairs:
            raise SystemExit(f"no {split} pair has a class of {args.run} ({classes})")
        ids = np.array([i for i, _ in pairs])
        targets = np.array([classes.index(c) for _, c in pairs])
        rows = rows_of(meta, ids)
        for method in methods:
            if store.path(args.run, method, split).exists():
                print(f"[xai] skip {method} {split} (exists)")
                continue
            t0 = time.time()
            parts = []
            for k in range(0, len(ids), BATCH):
                r = rows[k : k + BATCH]
                x = torch.from_numpy(np.asarray(sig[r], dtype=np.float32))
                ctx = XAIContext(
                    ids=ids[k : k + BATCH],
                    train_mean_mv=model.mu[:, 0].numpy(),
                    noise_lead1_std_mv=stats["noise_lead1_std_mv"],
                    normbeat_template=stats["normbeat_template"],
                    normbeat_offset=int(stats["normbeat_offset"]),
                    rpeaks=[seg["rpeaks"][j] for j in r],
                    seed=SEED,
                )
                parts.append(EXPLAINERS[method](model, x, torch.from_numpy(targets[k : k + BATCH]), ctx))
            e = parts[0]
            e.native = torch.cat([p.native for p in parts])
            e.group_time = torch.cat([p.group_time for p in parts])
            e.extra = {k: np.concatenate([p.extra[k] for p in parts]) for k in e.extra}
            params = {
                "seed": SEED,
                "batch": BATCH,
                "train_stats": {k: v for k, v in stats.items() if k != "normbeat_template"},
            }
            path = store.put(args.run, method, split, e, ids, classes, targets, params, time.time() - t0)
            print(
                f"[xai] {args.run} {method} {split}: {len(ids)} pairs, {time.time() - t0:.0f} s -> "
                f"{path.relative_to(REPO_ROOT)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
