#!/usr/bin/env python3
"""Block edits to raw data, final test results, secrets and the unlock flag (exit 2 = block, stderr goes to Claude)."""
import json
import os
import sys

PROTECTED = ("data/raw/", "results/final/", ".env", "results/FINAL_EVAL_UNLOCKED")
# Frozen once created: allow creation, block later edits.
# probe_ids.json is written in M2; prereg.yaml and clinical_masks.yaml in M9; PREREGISTRATION.md ships with the kit.
FROZEN_ONCE_CREATED = (
    "results/probe_ids.json",
    "configs/prereg.yaml",
    "configs/clinical_masks.yaml",
    "docs/PREREGISTRATION.md",
)

payload = json.load(sys.stdin)
path = (payload.get("tool_input") or {}).get("file_path", "") or ""
if any(p in path for p in PROTECTED):
    print(f"Blocked: {path} is protected (see CLAUDE.md data-split rules). Ask the human.", file=sys.stderr)
    sys.exit(2)
if any(path.endswith(p) for p in FROZEN_ONCE_CREATED) and os.path.exists(path):
    print(f"Blocked: {path} is frozen after creation. Ask the human to change it.", file=sys.stderr)
    sys.exit(2)
sys.exit(0)
