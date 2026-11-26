"""One-command local import of the DGX M14 chain output (D-043).

uv run python scripts/import_final.py <dir with results_final.tar.gz and SHA256SUMS>

1. SHA256SUMS checked; the tar is checked member by member (no absolute or .. paths) and extracted to a fresh
   results/dgx_inbox/final_<stamp>/; the inner bundles (results_q6 / results_m14 / results_m14_post) likewise;
2. the bundle's results/frozen_models.yaml must equal docs/M14_frozen_models.yaml, and results/final/MANIFEST.json
   must match every file (check_outputs --area final logic) before anything is copied;
3. merged into results/ without overwriting anything (every subtree is checked first; a different existing file
   stops the import before anything is copied): results/final, results/tables (the final tables),
   results/figures_final, results/xai_eval_v2 (Q6), the fold-10 probe-set stores and batteries (results/xai,
   xai_eval_m14, xai_eval_m14_r4b, xai_eval_m14_post, reliance_m14), results/dgx_stages,
   results/frozen_models.yaml;
4. a summary of check_outputs --area final and of the Q6 decision is printed and recorded in
   results/repro/import_final.json.
Results/final is written by the frozen evaluation on the DGX only; this script copies it unchanged.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from ecgxai.data import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from check_outputs import check_final  # noqa: E402
from import_dgx import merge_tree, safe_extract  # noqa: E402

RES = REPO_ROOT / "results"
MERGE = (
    "final",
    "figures_final",
    "xai_eval_v2",
    "xai",
    "xai_eval_m14",
    "xai_eval_m14_r4b",
    "xai_eval_m14_post",
    "reliance_m14",
    "dgx_stages",
)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clashes(src: Path, dst: Path) -> list[Path]:
    """Files of ``src`` that already exist under ``dst`` with different bytes."""
    return [
        dst / f.relative_to(src)
        for f in src.rglob("*")
        if f.is_file()
        and (dst / f.relative_to(src)).exists()
        and (dst / f.relative_to(src)).read_bytes() != f.read_bytes()
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="directory with results_final.tar.gz and SHA256SUMS")
    a = ap.parse_args()
    tar, sums = a.src / "results_final.tar.gz", a.src / "SHA256SUMS"
    expected = dict(reversed(line.split()) for line in sums.read_text().splitlines() if line.strip())
    if expected.get("results_final.tar.gz") != sha256(tar):
        raise SystemExit("results_final.tar.gz does not match SHA256SUMS")
    inbox = RES / "dgx_inbox" / time.strftime("final_%Y%m%d_%H%M%S")
    inbox.mkdir(parents=True)
    safe_extract(tar, inbox)
    for inner in ("results_q6.tar.gz", "results_m14.tar.gz", "results_m14_post.tar.gz"):
        if (inbox / inner).is_file():
            safe_extract(inbox / inner, inbox)
    got = inbox / "results"
    if (got / "frozen_models.yaml").read_bytes() != (REPO_ROOT / "docs" / "M14_frozen_models.yaml").read_bytes():
        raise SystemExit("the bundle's frozen_models.yaml differs from docs/M14_frozen_models.yaml")
    checks = check_final(got / "final", got / "frozen_models.yaml")
    bad = [name for name, ok, _ in checks if not ok]
    if any(n.startswith("MANIFEST") for n in bad):
        raise SystemExit(f"results/final in the bundle fails its MANIFEST: {bad}")
    report = {"inbox": str(inbox), "tar_sha256": expected["results_final.tar.gz"], "check_final_failures": bad}
    pairs = [(got / sub, RES / sub) for sub in (*MERGE, "tables") if (got / sub).is_dir()]
    clash = [str(c) for src, dst in pairs for c in clashes(src, dst)]
    if clash:  # checked for every subtree BEFORE anything is copied: no half import
        raise SystemExit(f"{len(clash)} files exist locally with different content (nothing copied): {clash[:5]}")
    for sub in MERGE:
        if (got / sub).is_dir():
            report[sub] = len(merge_tree(got / sub, RES / sub))
    if (got / "tables").is_dir():
        report["tables"] = len(merge_tree(got / "tables", RES / "tables"))
    if not (RES / "frozen_models.yaml").exists():
        (RES / "frozen_models.yaml").write_bytes((got / "frozen_models.yaml").read_bytes())
    dec = got / "dgx_stages" / "q6_decision.json"
    report["q6_decision"] = json.loads(dec.read_text()) if dec.is_file() else None
    (RES / "repro").mkdir(exist_ok=True)
    (RES / "repro" / "import_final.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    print(f"[import_final] check_outputs --area final: {len(checks) - len(bad)}/{len(checks)} PASS")


if __name__ == "__main__":
    main()
