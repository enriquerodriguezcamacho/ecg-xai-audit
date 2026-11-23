#!/usr/bin/env bash
# Sequential CPU queue (run-experiment skill, D-008): runs "<config> <seed>" lines of a queue file one at a time.
# Usage: bash scripts/launch_grid.sh <queue name | path>   (queue name -> configs/train/grid/queues/<name>.txt)
# A line whose run already finished at the current sha (results/runs/<name>_s<seed>_<sha>/metrics_val.json) is skipped, so the queue can be
# restarted after an interruption; a failed run is logged and the queue continues.
# DEVICE (cpu | cuda) is passed to train.py (default cpu, D-020).
# PY overrides the interpreter (the queue worktree uses the main venv with PYTHONPATH=<worktree>/src).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
Q="${1:?queue name or file}"
[[ -f "$Q" ]] || Q="configs/train/grid/queues/$Q.txt"
[[ -f "$Q" ]] || { echo "no queue $Q" >&2; exit 2; }
mkdir -p logs
PY="${PY:-uv run python}"
while read -r cfg seed; do
  [[ -z "${cfg:-}" || "$cfg" == \#* ]] && continue
  name="$($PY -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$cfg")"
  sha="$(git rev-parse --short HEAD)"
  # only a finished run of the current sha counts (CPU 8b0a2aa runs must not skip GPU re-runs, D-020)
  if [[ -f "results/runs/${name}_s${seed}_${sha}/metrics_val.json" ]]; then
    echo "[queue] skip $name s$seed (finished)"; continue
  fi
  log="logs/${name}_s${seed}_${sha}.log"
  echo "[queue] $(date -Iseconds) start $name s$seed -> $log"
  if $PY scripts/train.py --config "$cfg" --seed "$seed" --device "${DEVICE:-cpu}" >"$log" 2>&1; then
    echo "[queue] $(date -Iseconds) done  $name s$seed"
  else
    echo "[queue] $(date -Iseconds) FAILED $name s$seed (see $log)"
  fi
done <"$Q"
echo "[queue] $(date -Iseconds) queue $Q finished"
