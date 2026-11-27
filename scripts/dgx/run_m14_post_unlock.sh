#!/usr/bin/env bash
# M14, DGX, AFTER the human unlock (D-038): the random-logit check (P2.3) on the fold-10 probe set. It draws the
# alternative class c' among the record's negative classes, i.e. it reads fold-10 labels, so it runs only when
# results/FINAL_EVAL_UNLOCKED exists (created by the human on this machine too) and after run_m14.sh finished.
# Output: results/xai_eval_m14_post/<R1 s0>/probe_test/ and results_m14_post.tar.gz. Log: logs/dgx_run_m14_post.log.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH=$PWD/src  # this checkout's code and REPO_ROOT, not an editable install elsewhere
[[ -f .dgx_env ]] && source .dgx_env
PY=.venv/bin/python
log() { echo "[run_m14_post] $(date -Iseconds) $*"; }
[[ -f results/FINAL_EVAL_UNLOCKED ]] || { log "results/FINAL_EVAL_UNLOCKED missing: the human unlocks first; stop"; exit 2; }
cmp -s results/frozen_models.yaml docs/M14_frozen_models.yaml \
  || { log "results/frozen_models.yaml missing or different from docs/M14_frozen_models.yaml: stop"; exit 2; }
[[ -f results/dgx_stages/m14_battery.done ]] || { log "run_m14.sh stage e2 not finished: stop"; exit 2; }
mkdir -p results/dgx_stages logs
R1=resnet1d_wang_superdiag_s0_597f401
if [[ ! -f results/dgx_stages/m14_post_random_logit.done ]]; then
  log "random logit (P2.3) on probe_test"
  $PY scripts/run_xai_eval.py --run $R1 --split probe_test --suite core --only random_logit --device cuda \
    --out results/xai_eval_m14_post
  $PY -c "import json; from ecgxai.utils import runtime_info; print(json.dumps(runtime_info('cuda')))" \
    > results/dgx_stages/m14_post_random_logit.done
fi
tar -czf results_m14_post.tar.gz.tmp results/xai_eval_m14_post results/dgx_stages logs && mv results_m14_post.tar.gz.tmp results_m14_post.tar.gz
log "results_m14_post.tar.gz ($(du -h results_m14_post.tar.gz | cut -f1)); DONE"
