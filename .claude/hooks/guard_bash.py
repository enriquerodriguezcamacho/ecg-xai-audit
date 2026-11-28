#!/usr/bin/env python3
"""Bash guard (PreToolUse hook). Approved by the human on 2026-11-26 as a narrower replacement of the first guard and
activated on 2026-11-28, after the frozen final evaluation. Three protections, narrowed to what they are meant to stop:

1. running the frozen final evaluation before the human unlock: blocks the script only when it is the program being
   run (python / python3 / uv run [opts] python <path>/final_eval.py, or `make final-eval` as a command), so reading,
   grepping, diffing or editing the file, and mentioning the target in a commit message or PR text, pass;
2. the unlock flag: blocks only commands that create, move or remove it (touch, cp, mv, ln, rm, tee, install, or a
   shell redirection into it); checks such as `test -f` or `ls` pass;
3. recursive deletion under data/: unchanged.
tests/unit/test_guard_bash.py exercises the three rules on example commands.
"""

import json
import os
import re
import sys

FLAG = "FINAL_EVAL_UNLOCKED"
SEP = r"(?:^|[;&|(]\s*|\$\(\s*|`\s*)"  # start of a (sub)command
RUN_FINAL = re.compile(
    SEP
    + r"(?:env\s+(?:\S+=\S*\s+)*)?(?:\S*/)?(?:python3?|uv\s+run(?:\s+--?\S+(?:\s+\S+)?)*?\s+python3?)"
    + r"\s+(?:-\S+\s+)*(?:\S*/)?final_eval\.py\b"
)
MAKE_FINAL = re.compile(SEP + r"make\s+(?:-\S+\s+|\S+=\S*\s+)*final-eval\b")
WRITE_FLAG = re.compile(
    SEP + r"(?:sudo\s+)?(?:touch|cp|mv|ln|rm|tee|install|truncate)\b[^;&|]*" + FLAG + r"|>>?\s*\S*" + FLAG
)
RM_DATA = re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*\s+.*\bdata\b")


def verdict(cmd: str, root: str) -> str | None:
    """The blocking message for ``cmd``, or None if it may run."""
    unlocked = os.path.exists(os.path.join(root, "results", FLAG))
    if (RUN_FINAL.search(cmd) or MAKE_FINAL.search(cmd)) and not unlocked:
        return f"Blocked: final evaluation on fold 10 requires the human to create results/{FLAG} (milestone M14)."
    if WRITE_FLAG.search(cmd):
        return "Blocked: only the human may create or remove the unlock flag."
    if RM_DATA.search(cmd):
        return "Blocked: recursive deletion under data/."
    return None


if __name__ == "__main__":
    payload = json.load(sys.stdin)
    msg = verdict((payload.get("tool_input") or {}).get("command", "") or "", os.environ.get("CLAUDE_PROJECT_DIR", "."))
    if msg:
        print(msg, file=sys.stderr)
        sys.exit(2)
    sys.exit(0)
