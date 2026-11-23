"""Write results/probe_ids.json once (SPEC §2.4). Selection is by true label only; never rerun after it exists."""

import json

from ecgxai.data import RAW_PTBXL
from ecgxai.data.cache import load_meta
from ecgxai.data.labels import LOCALISATION_CODE_TARGETS, load_metadata
from ecgxai.data.probes import PROBE_PATH, build_probes, with_code_targets, write_probes
from ecgxai.data.splits import make_splits


def main() -> None:
    if PROBE_PATH.exists():
        print(f"[make_probes] {PROBE_PATH} exists (frozen); nothing to do")
        return
    meta = with_code_targets(load_meta(), load_metadata(RAW_PTBXL), LOCALISATION_CODE_TARGETS)  # D-016
    p = build_probes(meta, make_splits(meta))
    write_probes(p)
    sizes = {k: len(v) for k, v in p.items() if isinstance(v, list)}
    print(json.dumps({"sizes": sizes, "sha256": p["sha256"]}))


if __name__ == "__main__":
    main()
