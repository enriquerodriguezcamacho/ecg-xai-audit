"""Development parameters that the frozen evaluation recomputes on the DGX must equal those fixed on the laptop.

uv run python scripts/dgx/m14_dev_params.py write   -> docs/m14_expected_dev_params.json (laptop, development data)
python scripts/dgx/m14_dev_params.py check          -> recompute in this checkout (REPO_ROOT) and compare; exit 1 on
                                                       any mismatch (m14_chain.sh, right after the input check)
Compared: per-class F1 thresholds of every frozen run (val_a), temperature and conformal controller of the main run,
ThresholdOptimizer of R1 s0-s2 (val_a, random_state fixed); discrete values exactly, continuous within 1e-6.
"""

import json
import sys

from ecgxai.data import REPO_ROOT
from ecgxai.data.cache import load_meta
from ecgxai.interventions.dev_params import compare, compute
from ecgxai.xai_eval.criteria import load_prereg

EXPECTED = REPO_ROOT / "docs" / "m14_expected_dev_params.json"


def current() -> dict:
    runs = [
        ln.strip()[2:]
        for ln in (REPO_ROOT / "docs" / "M14_frozen_models.yaml").read_text().splitlines()
        if ln.strip().startswith("- ")
    ]
    target = load_prereg()["criteria"]["P8.5"]["recall_target"]
    return compute(REPO_ROOT / "results" / "runs", load_meta(), runs, target)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "write":
        EXPECTED.write_text(json.dumps(current(), indent=1) + "\n")
        print(f"[dev_params] {EXPECTED} written")
    elif cmd == "check":
        bad = compare(json.loads(EXPECTED.read_text()), json.loads(json.dumps(current())))
        for b in bad[:50]:
            print(f"[dev_params] MISMATCH {b}")
        print(f"[dev_params] {'OK: identical to development' if not bad else f'{len(bad)} mismatches'}")
        sys.exit(1 if bad else 0)
    else:
        raise SystemExit(__doc__)
