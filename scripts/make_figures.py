"""Build report figures from results/ (registry in ecgxai.viz.figures; docs/FIGURES.md)."""

import argparse

from ecgxai.data import REPO_ROOT
from ecgxai.viz.figures import FIGURES


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fig", help=f"one of {sorted(FIGURES)}")
    g.add_argument("--all", action="store_true")
    args = ap.parse_args()
    for fid in sorted(FIGURES) if args.all else [args.fig]:
        for p in FIGURES[fid]():
            print(f"[figures] {fid} -> {p.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
