#!/usr/bin/env bash
# Start scripts/dgx/run_all.sh detached: tmux session "dgx" if tmux exists, else nohup; log logs/dgx_run_all.log.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p logs
CMD="bash -o pipefail -c 'bash scripts/dgx/run_all.sh 2>&1 | tee -a logs/dgx_run_all.log; echo EXIT \${PIPESTATUS[0]} >> logs/dgx_run_all.log'"
if command -v tmux >/dev/null; then
  tmux has-session -t dgx 2>/dev/null && { echo "tmux session dgx already running: tmux attach -t dgx"; exit 0; }
  tmux new -d -s dgx "$CMD"
  echo "started in tmux session dgx; progress: tail -f logs/dgx_run_all.log  (or tmux attach -t dgx)"
else
  nohup bash -c "$CMD" > /dev/null 2>&1 &
  echo "started with nohup (pid $!); progress: tail -f logs/dgx_run_all.log"
fi
