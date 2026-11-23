"""Write results/probe_ids.json once (SPEC §2.4). Selection is by true label only; never rerun after it exists."""

import json

from ecgxai.data.cache import load_meta
from ecgxai.data.probes import PROBE_PATH, build_probes, write_probes
from ecgxai.data.splits import make_splits


def main() -> None:
    if PROBE_PATH.exists():
        print(f"[make_probes] {PROBE_PATH} exists (frozen); nothing to do")
        return
    meta = load_meta()
    p = build_probes(meta, make_splits(meta))
    write_probes(p)
    sizes = {k: len(v) for k, v in p.items() if isinstance(v, list)}
    print(json.dumps({"sizes": sizes, "sha256": p["sha256"]}))


if __name__ == "__main__":
    main()
