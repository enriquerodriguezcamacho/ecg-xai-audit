#!/usr/bin/env python3
"""On Stop, run fast unit tests; if they fail, block stopping once so Claude sees the failure (VERIFY stop_hook_active)."""
import json
import os
import subprocess
import sys

payload = json.load(sys.stdin)
root = os.environ.get("CLAUDE_PROJECT_DIR", ".")
# Skip until M0 has created uv.lock and tests/, and while planning.
if payload.get("permission_mode") == "plan" or not all(os.path.exists(os.path.join(root, f)) for f in ("Makefile", "uv.lock", "tests")):
    sys.exit(0)
if payload.get("stop_hook_active"):
    sys.exit(0)  # avoid loops: already continuing because of this hook
res = subprocess.run(["make", "test"], capture_output=True, text=True, cwd=root)
if res.returncode != 0:
    print("Fast tests fail; fix before finishing:\n" + res.stdout[-3000:] + res.stderr[-1000:], file=sys.stderr)
    sys.exit(2)
sys.exit(0)
