"""Compute and cache local explanations (SPEC §8) for one run on a probe split.

uv run python scripts/run_xai.py --run <run_id> --methods course,controls --split probe_val[,probe_val_sub]
probe_test* only for run_ids in results/frozen_models.yaml (M14).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta, load_segments, load_signals, rows_of
from ecgxai.data.probes import PROBE_PATH, probe_sha256, probe_targets
from ecgxai.models.io import load_run
from ecgxai.utils import resolve_device, runtime_info
from ecgxai.xai.context import build_context, train_stats
from ecgxai.xai.registry import EXPLAINERS, check_split_allowed, method_params, resolve_methods
from ecgxai.xai.store import AttributionStore

BATCH = 16
SEED = 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--methods", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--n", type=int, default=None, help="first n pairs only (smoke runs; use with --store-root)")
    ap.add_argument(
        "--store-root",
        type=lambda v: Path(v).resolve(),
        default=None,
        help="attribution store root (default results/xai)",
    )
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"), help="cpu (default, laptop) or cuda (DGX)")
    args = ap.parse_args()
    device = resolve_device(args.device)
    if args.n is not None and args.store_root is None:
        raise SystemExit("--n writes partial attributions: give a separate --store-root (e.g. results/_smoke/xai)")
    if not PROBE_PATH.is_file():
        raise SystemExit("results/probe_ids.json does not exist (run scripts/make_probes.py once)")
    probes = json.loads(PROBE_PATH.read_text())
    if probes["sha256"] != probe_sha256(probes):
        raise SystemExit("probe_ids.json hash mismatch")
    methods = resolve_methods(args.methods)
    model, classes = load_run(args.run)
    model = model.to(device)
    env = runtime_info(args.device)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    meta, sig, seg = load_meta(), load_signals(), load_segments()
    stats = train_stats()
    store = AttributionStore(args.store_root) if args.store_root else AttributionStore()
    for split in args.split.split(","):
        check_split_allowed(args.run, split)
        ids, targets = probe_targets(probes[split], classes)  # raises if a pair has no output (no silent drops)
        ids, targets = ids[: args.n], targets[: args.n]
        rows = rows_of(meta, ids)
        for method in methods:
            if store.path(args.run, method, split).exists():
                print(f"[xai] skip {method} {split} (exists)")
                continue
            t0 = time.time()
            parts = []
            for k in range(0, len(ids), BATCH):
                r = rows[k : k + BATCH]
                x = torch.from_numpy(np.asarray(sig[r], dtype=np.float32)).to(device)
                ctx = build_context(ids[k : k + BATCH], r, model, stats, seg["rpeaks"], SEED)
                tb = torch.from_numpy(targets[k : k + BATCH]).to(device)
                ex = EXPLAINERS[method](model, x, tb, ctx)
                ex.native, ex.group_time = ex.native.detach().cpu(), ex.group_time.detach().cpu()
                parts.append(ex)
            e = parts[0]
            e.native = torch.cat([p.native for p in parts])
            e.group_time = torch.cat([p.group_time for p in parts])
            e.extra = {k: np.concatenate([p.extra[k] for p in parts]) for k in e.extra}
            params = {
                "method": method_params(method),
                "runtime": env,
                "seed": SEED,
                "batch": BATCH,
                "train_stats": {k: v for k, v in stats.items() if k != "normbeat_template"},
                "probe_classes": [c for _, c in probes[split]],  # probe names (LAFB) next to logit targets (D-016)
            }
            path = store.put(args.run, method, split, e, ids, classes, targets, params, time.time() - t0)
            print(
                f"[xai] {args.run} {method} {split}: {len(ids)} pairs, {time.time() - t0:.0f} s -> "
                f"{path.relative_to(REPO_ROOT)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
