#!/usr/bin/env bash
# Format and lint the edited Python file; non-blocking (PostToolUse runs after the edit).
f=$(python3 -c 'import json,sys; print((json.load(sys.stdin).get("tool_input") or {}).get("file_path",""))')
if [[ "$f" == *.py && -f "$f" ]] && command -v uv >/dev/null 2>&1 && [[ -f "${CLAUDE_PROJECT_DIR:-.}/pyproject.toml" ]]; then
  uv run ruff format "$f" >/dev/null 2>&1
  uv run ruff check --fix "$f" 1>&2 || exit 1
fi
exit 0
