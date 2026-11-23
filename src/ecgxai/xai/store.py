"""Attribution store (SPEC §8.4): results/xai/<run_id>/<method>/<split>.npz, written once."""

import json
import subprocess
from pathlib import Path

import numpy as np

from ecgxai.data import REPO_ROOT
from ecgxai.xai.base import Explanation

ROOT = REPO_ROOT / "results" / "xai"


class AttributionStore:
    def __init__(self, root: Path = ROOT) -> None:
        self.root = Path(root)

    def path(self, run_id: str, method: str, split: str) -> Path:
        return self.root / run_id / method / f"{split}.npz"

    def put(
        self,
        run_id: str,
        method: str,
        split: str,
        explanation: Explanation,
        ids: np.ndarray,
        classes: list[str],
        targets: np.ndarray,
        params: dict,
        seconds: float,
    ) -> Path:
        """Write native (float16), group_time (float32), ids, classes, targets, extra_<k> arrays and meta json."""
        p = self.path(run_id, method, split)
        if p.exists():
            raise FileExistsError(f"{p} exists; attributions are written once")
        p.parent.mkdir(parents=True, exist_ok=True)
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REPO_ROOT
        ).stdout.strip()
        meta = {
            "method": method,
            "kind": explanation.kind,
            "params": params,
            "git_sha": sha,
            "seconds": seconds,
            "run_id": run_id,
            "split": split,
        }
        extra = {f"extra_{k}": np.asarray(v) for k, v in explanation.extra.items()}
        np.savez(
            p,
            native=explanation.native.numpy().astype(np.float16),
            group_time=explanation.group_time.numpy(),
            ids=np.asarray(ids),
            classes=np.asarray(classes),
            targets=np.asarray(targets),
            meta=json.dumps(meta),
            **extra,
        )
        return p

    def get(self, run_id: str, method: str, split: str) -> dict:
        with np.load(self.path(run_id, method, split)) as z:
            out = {k: z[k] for k in z.files}
        out["meta"] = json.loads(str(out["meta"]))
        return out
