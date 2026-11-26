#!/usr/bin/env bash
# M14 explanations on the fold-10 probe sets (DGX GPU, D-035/D-037). NOT launched by Claude: the human decides when.
# Precondition: results/frozen_models.yaml exists and is byte-identical to docs/M14_frozen_models.yaml (the
# human-reviewed list); run_xai / run_xai_eval / run_reliance refuse any fold-10 probe set for a run not in it.
# No fold-10 label metric is computed here (no AUROC, no PFI, no P7 population change): those belong to the frozen
# final evaluation on the laptop, after the human creates the unlock flag. Nothing here needs that flag.
# Stages (marker results/dgx_stages/m14_<stage>.done; inner steps resume because existing stores are skipped):
#   e1 xai      : course + controls maps on probe_test for R1 s0-s4, R3 s0, R4, R4b; R2 s0 on probe_test_sub
#   e2 battery  : core battery on R1 s0 (R4 label, seeds s1-s4, R3 arch, R2 localisation, P4.1 robustness, P3.1 with
#                 infill) WITHOUT random_logit, which reads fold-10 labels and runs only after the unlock
#                 (scripts/dgx/run_m14_post_unlock.sh, D-038) + exploratory R4b label
#   e3 reliance : per-sample artefact coverage ratio and dlogit on probe_test for the six R9 models
# Bundle after every stage: results_m14.tar.gz in the repo root. Log: logs/dgx_run_m14.log (launch via tmux/nohup).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH=$PWD/src  # this checkout's code and REPO_ROOT, not an editable install elsewhere
[[ -f .dgx_env ]] && source .dgx_env
PY=.venv/bin/python
export DEVICE=cuda
G=597f401
R1=resnet1d_wang_superdiag_s0_$G; R3=xresnet1d50_superdiag_s0_$G; R2=resnet1d_wang_subdiag_s0_$G
R4=resnet1d_wang_superdiag_shuffled_s0_$G; R4B=resnet1d_wang_superdiag_shuffled_memorize_s0_09a2650
SEEDS=resnet1d_wang_superdiag_s1_$G,resnet1d_wang_superdiag_s2_$G,resnet1d_wang_superdiag_s3_$G,resnet1d_wang_superdiag_s4_$G
TS=probe_test   # fold-10 probe set (frozen run_ids only)
# every core check except random_logit (D-038: it draws c' among the record's negative classes = fold-10 labels)
PRE_UNLOCK_CHECKS=completeness,mprt,label,deletion,insertion,agreement,seed,arch,localization,complexity,amplitude,robustness
# D-039: zero,mean,interp,infill if the Q6 infill blocks took < 30 min on the GPU, else zero,mean,interp; set it explicitly
STRATEGIES=${M14_STRATEGIES:?set M14_STRATEGIES from the Q6 infill wall time recorded in docs/dev/DGX_STATUS.md (D-039)}
mkdir -p results/dgx_stages logs
log() { echo "[run_m14] $(date -Iseconds) $*"; }
cmp -s results/frozen_models.yaml docs/M14_frozen_models.yaml \
  || { log "results/frozen_models.yaml missing or different from docs/M14_frozen_models.yaml: stop"; exit 2; }
done_stage() { [[ -f "results/dgx_stages/m14_$1.done" ]]; }
mark() { $PY -c "import json; from ecgxai.utils import runtime_info; print(json.dumps(runtime_info('cuda')))" \
           > "results/dgx_stages/m14_$1.done"; }
bundle() {
  local items=(results/dgx_stages results/frozen_models.yaml)
  for r in $R1 ${SEEDS//,/ } $R3 $R4 $R4B $R2; do [[ -d results/xai/$r ]] && items+=("results/xai/$r"); done
  for p in results/xai_eval_m14 results/xai_eval_m14_r4b results/reliance_m14; do [[ -e $p ]] && items+=("$p"); done
  items+=(logs)
  tar -czf results_m14.tar.gz.tmp "${items[@]}" && mv results_m14.tar.gz.tmp results_m14.tar.gz
  log "results_m14.tar.gz updated ($(du -h results_m14.tar.gz | cut -f1))"
}
log "env: $($PY -c "import json; from ecgxai.utils import runtime_info; print(json.dumps(runtime_info('cuda')))")"

# ---- e1. XAI on the fold-10 probe sets ----
if ! done_stage xai; then
  for r in $R1 ${SEEDS//,/ } $R3 $R4 $R4B; do
    log "stage e1: xai $r $TS"
    $PY scripts/run_xai.py --run "$r" --methods course,controls --split $TS --device cuda
  done
  log "stage e1: xai $R2 ${TS}_sub"
  $PY scripts/run_xai.py --run $R2 --methods course,controls --split ${TS}_sub --device cuda
  mark xai; bundle
fi

# ---- e2. battery (core suite, same checks as stage d on probe_val, plus seeds s1-s4 for P5.2) ----
if ! done_stage battery; then
  log "stage e2: core battery on $TS"
  $PY scripts/run_xai_eval.py --run $R1 --split $TS --suite core --only "$PRE_UNLOCK_CHECKS" --strategies "$STRATEGIES" --shuffled-run $R4 \
    --seed-runs $SEEDS --arch-run $R3 --sub-run $R2 --device cuda --out results/xai_eval_m14
  log "stage e2: exploratory label randomisation against $R4B (D-031)"
  $PY scripts/run_xai_eval.py --run $R1 --split $TS --suite core --only label --shuffled-run $R4B \
    --device cuda --out results/xai_eval_m14_r4b
  mark battery; bundle
fi

# ---- e3. salience vs reliance, per-sample table only ----
if ! done_stage reliance; then
  log "stage e3: reliance on $TS (six R9 models)"
  $PY scripts/run_reliance.py --sha $G --methods course --device cuda --split $TS --out results/reliance_m14
  mark reliance; bundle
fi
log "M14 DGX STAGES DONE"
