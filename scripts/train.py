"""Train one run from a YAML config (SPEC §5-6). ``--dry-run`` runs one batch and prints the run_id and output dir."""

import argparse

from ecgxai.config import load_config
from ecgxai.train.loop import train


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    train(load_config(args.config), seed=args.seed, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
