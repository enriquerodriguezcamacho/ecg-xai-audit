"""Gate G2 helper: seconds per training batch (forward + backward + step) for config variants, same machine settings
as scripts/train.py. Used to compare variants (> 10 % rule of M5); absolute s/epoch comes from timed epochs.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import yaml

from ecgxai.config import validate_dict
from ecgxai.data.cache import PROCESSED
from ecgxai.data.normalization import Normalizer
from ecgxai.models import build_model
from ecgxai.models.wrappers import LeadSubsetModel, NormalizedModel

VARIANTS = {
    "resnet1d_wang_superdiag": {},
    "resnet1d_wang_subdiag": {"task": "subdiag"},
    "resnet1d_wang_leads_k1": {"data": {"leads": ["I"]}},
    "resnet1d_wang_leads_k3": {"data": {"leads": ["I", "II", "V2"]}},
    "xresnet1d50_superdiag": {"model": {"arch": "xresnet1d50", "kernel_size": 5, "widen": 1.0}},
    "xresnet1d50_widen0.5": {"model": {"arch": "xresnet1d50", "kernel_size": 5, "widen": 0.5}},
}


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(a[k], v) if isinstance(v, dict) else v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, help="base config (R1)")
    ap.add_argument("--batches", type=int, required=True)
    ap.add_argument("--device", required=True, choices=("cpu", "cuda"))
    ap.add_argument("--variants", default="all", help="comma-separated VARIANTS keys or 'all'")
    args = ap.parse_args()
    dev = args.device
    names = list(VARIANTS) if args.variants == "all" else args.variants.split(",")
    base = yaml.safe_load(open(args.base))
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - base["train"]["num_workers"]))
    norm = Normalizer.load(PROCESSED / "normalizer.json")
    res = {}
    for name in names:
        over = VARIANTS[name]
        cfg = validate_dict(_merge(base, over))
        torch.manual_seed(0)
        n_cls = 5 if cfg.task == "superdiag" else 23
        kw = (
            {}
            if cfg.model.arch == "resnet1d_wang"
            else {"kernel_size": cfg.model.kernel_size, "widen": cfg.model.widen}
        )
        leads = cfg.leads
        inner = build_model(cfg.model.arch, n_classes=n_cls, in_leads=len(leads) if leads else 12, **kw)
        model = (LeadSubsetModel(inner, leads, norm) if leads else NormalizedModel(inner, norm)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randn(cfg.optim.batch_size, 12, cfg.data.crop_len, device=dev)
        y = (torch.rand(cfg.optim.batch_size, n_cls, device=dev) < 0.2).float()
        times = []
        model.train()
        for i in range(args.batches + 2):
            t0 = time.perf_counter()
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(model(x), y).backward()
            opt.step()
            if dev == "cuda":
                torch.cuda.synchronize()
            if i >= 2:
                times.append(time.perf_counter() - t0)
        res[name] = float(np.median(times))
        print(f"{name}: {res[name]:.3f} s/batch", flush=True)
    ref = res.get("resnet1d_wang_superdiag")
    print(
        json.dumps(
            {k: {"s_per_batch": v, "ratio_vs_R1": v / ref if ref else None} for k, v in res.items()} | {"device": dev},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
