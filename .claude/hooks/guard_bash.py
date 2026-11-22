#!/usr/bin/env python3
"""Block test-set evaluation unless the human created results/FINAL_EVAL_UNLOCKED; block destructive ops on data/."""
import json
import os
import re
import sys

payload = json.load(sys.stdin)
cmd = (payload.get("tool_input") or {}).get("command", "") or ""
root = os.environ.get("CLAUDE_PROJECT_DIR", ".")

if re.search(r"make\s+final-eval\b|(python3?|uv\s+run)[^;&|]*final_eval\.py", cmd) and not os.path.exists(os.path.join(root, "results", "FINAL_EVAL_UNLOCKED")):
    print("Blocked: final evaluation on fold 10 requires the human to create results/FINAL_EVAL_UNLOCKED (milestone M14).", file=sys.stderr)
    sys.exit(2)
if "FINAL_EVAL_UNLOCKED" in cmd:
    print("Blocked: only the human may create or remove the unlock flag.", file=sys.stderr)
    sys.exit(2)
if re.search(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*\s+.*\bdata\b", cmd):
    print("Blocked: recursive deletion under data/.", file=sys.stderr)
    sys.exit(2)
sys.exit(0)
