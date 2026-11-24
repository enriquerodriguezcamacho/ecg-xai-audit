#!/usr/bin/env bash
# DGX compute (D-035). Started by scripts/dgx/launch.sh (tmux, or nohup if tmux is missing), log logs/dgx_run_all.log.
# Stages (each skipped when its marker results/dgx_stages/<stage>.done exists; inner steps also resume):
#   a smoke   : CUDA equivalence tests; 5-pair XAI on cuda; 5-pair battery once without checkpoints and once
#               checkpointed, cut half-way (ECGXAI_EVAL_STOP_AFTER) and resumed; both must be identical -> else stop
#   b r4b     : exploratory R4b training (D-031), skipped when its metrics_val.json exists
#   c xai     : make xai on cuda for R1 s0, R1 s1, R3 s0 (probe_val) and R2 s0 (probe_val_sub)
#   d battery : core battery on cuda (checkpointed, resumes) + exploratory label randomisation against R4b
# After every stage: results_dgx.tar.gz (cumulative) in the repo root; every output records sha / torch / CUDA / GPU.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[[ -f .dgx_env ]] && source .dgx_env
PY=.venv/bin/python
export DEVICE=cuda
R1=resnet1d_wang_superdiag_s0_597f401; R1S1=resnet1d_wang_superdiag_s1_597f401; R3=xresnet1d50_superdiag_s0_597f401
R2=resnet1d_wang_subdiag_s0_597f401; R4=resnet1d_wang_superdiag_shuffled_s0_597f401
R4B_CFG=configs/train/exploratory/resnet1d_wang_superdiag_shuffled_memorize.yaml
mkdir -p results/dgx_stages logs
log() { echo "[run_all] $(date -Iseconds) $*"; }
done_stage() { [[ -f "results/dgx_stages/$1.done" ]]; }
mark() { $PY -c "import json,sys; from ecgxai.utils import runtime_info; print(json.dumps(runtime_info('cuda')))" \
           > "results/dgx_stages/$1.done"; }
bundle() {
  local items=(results/dgx_stages results/dgx_env.json)
  for p in results/xai results/xai_eval results/xai_eval_r4b results/_smoke_dgx; do [[ -e $p ]] && items+=("$p"); done
  for d in results/runs/resnet1d_wang_superdiag_shuffled_memorize_s0_*; do [[ -d $d ]] && items+=("$d"); done
  items+=(logs)
  tar -czf results_dgx.tar.gz.tmp "${items[@]}" && mv results_dgx.tar.gz.tmp results_dgx.tar.gz
  log "results_dgx.tar.gz updated ($(du -h results_dgx.tar.gz | cut -f1))"
}
$PY -c "import json; from ecgxai.utils import runtime_info; print(json.dumps(runtime_info('cuda'), indent=1))" \
  > results/dgx_env.json
log "env: $(tr -d '\n ' < results/dgx_env.json)"

# ---- a. smoke ----
if ! done_stage smoke; then
  log "stage a: CUDA tests"
  $PY -m pytest tests/unit/test_device.py -q
  S=results/_smoke_dgx
  for spec in "$R1 probe_val" "$R1S1 probe_val" "$R3 probe_val" "$R2 probe_val_sub"; do
    set -- $spec
    $PY scripts/run_xai.py --run "$1" --methods course,controls --split "$2" --n 5 --store-root $S/xai_n5 --device cuda
  done
  EV=(--run $R1 --split probe_val --suite core --n 5 --store-root $S/xai_n5 --device cuda --block 2
      --shuffled-run $R4 --seed-runs $R1S1 --arch-run $R3 --sub-run $R2)
  [[ -f $S/eval_plain/$R1/probe_val_n5/verdicts.json ]] || $PY scripts/run_xai_eval.py "${EV[@]}" --out $S/eval_plain --no-checkpoint
  if [[ ! -f $S/eval_ckpt/$R1/probe_val_n5/verdicts.json ]]; then
    ECGXAI_EVAL_STOP_AFTER=150 $PY scripts/run_xai_eval.py "${EV[@]}" --out $S/eval_ckpt || log "interrupted on purpose"
    $PY scripts/run_xai_eval.py "${EV[@]}" --out $S/eval_ckpt
  fi
  $PY scripts/dgx/compare_battery.py $S/eval_plain/$R1/probe_val_n5 $S/eval_ckpt/$R1/probe_val_n5
  mark smoke; bundle
fi

# ---- b. R4b ----
if ! done_stage r4b; then
  if compgen -G "results/runs/resnet1d_wang_superdiag_shuffled_memorize_s0_*/metrics_val.json" >/dev/null; then
    log "stage b: R4b already trained"
  else
    log "stage b: training R4b on cuda"
    $PY scripts/train.py --config $R4B_CFG --seed 0 --device cuda
  fi
  mark r4b; bundle
fi

# ---- c. make xai ----
if ! done_stage xai; then
  for spec in "$R1 probe_val" "$R1S1 probe_val" "$R3 probe_val" "$R2 probe_val_sub"; do
    set -- $spec
    log "stage c: make xai $1 $2"
    $PY scripts/run_xai.py --run "$1" --methods course,controls --split "$2" --device cuda
  done
  $PY scripts/check_outputs.py --area xai || log "check_outputs xai reported failures (P3.6 is a result, see the log)"
  mark xai; bundle
fi

# ---- d. battery ----
if ! done_stage battery; then
  log "stage d: core battery"
  $PY scripts/run_xai_eval.py --run $R1 --split probe_val --suite core --shuffled-run $R4 --seed-runs $R1S1 \
    --arch-run $R3 --sub-run $R2 --device cuda
  R4B=$(ls -d results/runs/resnet1d_wang_superdiag_shuffled_memorize_s0_* 2>/dev/null | head -1 | xargs -r basename)
  if [[ -n "$R4B" ]]; then
    log "stage d: exploratory label randomisation against $R4B (D-031; not pre-registered)"
    $PY scripts/run_xai_eval.py --run $R1 --split probe_val --suite core --only label --shuffled-run "$R4B" \
      --device cuda --out results/xai_eval_r4b
  fi
  mark battery; bundle
fi
log "ALL STAGES DONE"
