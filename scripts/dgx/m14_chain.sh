#!/usr/bin/env bash
# M14 end to end on the DGX (D-043): Q6 -> run_m14.sh -> [human unlock] -> post-unlock -> frozen evaluation -> bundle.
# Resumable: every step leaves a marker in $WT/results/dgx_stages/chain_<step>.done and is skipped once done; the
# inner scripts resume their own blocks. Launch in tmux:   bash <DGX_HOME>/XAI/wt-m14/scripts/dgx/m14_chain.sh
# (the first launch, before the worktree exists:  git -C <DGX_HOME>/XAI/ecg-xai-audit fetch origin &&
#  git -C <DGX_HOME>/XAI/ecg-xai-audit show origin/feat/m14-final:scripts/dgx/m14_chain.sh > <DGX_HOME>/XAI/m14_chain.sh &&
#  bash <DGX_HOME>/XAI/m14_chain.sh)
# Steps:
#  a) clean worktree <DGX_HOME>/XAI/wt-m14 at origin/feat/m14-final (sha pinned at the first run), results/ assembled from
#     m14_state.tar.gz (upload) + hard links to the GPU attribution store already on the DGX; every input verified
#     against docs/m14_inputs_manifest.json (sha256); anything missing or different -> stop; the development parameters
#     the frozen evaluation recomputes (thresholds, temperature, conformal controller, ThresholdOptimizer with
#     random_state 0) must equal docs/m14_expected_dev_params.json (discrete exactly, continuous within 1e-6) -> else stop;
#  b) stop unless results/frozen_models.yaml == docs/M14_frozen_models.yaml (the human copies it by hand);
#  c) Q6: battery v2 on probe_val (P4.1 + infill), block timings -> the D-039 30-minute rule decides M14_STRATEGIES
#     mechanically; times, decision and a P4.1 development summary appended to docs/dev/DGX_STATUS.md for the human;
#  d) run_m14.sh with that M14_STRATEGIES (fold-10 probe sets, no label-reading check);
#  e) waits (checks every minute) until the human creates results/FINAL_EVAL_UNLOCKED; this script NEVER creates it;
#  f) run_m14_post_unlock.sh, then `make final-eval` ONCE (--device cuda, forward only), make_tables --final,
#     check_outputs --area final, figures of the fold-10 probe set;
#  g) results_final.tar.gz + SHA256SUMS in <DGX_HOME>/ondemand/xfer/ (results/final, final tables / figures, the Q6 / M14 /
#     post-unlock bundles, docs/dev/DGX_STATUS.md, logs).
set -euo pipefail
MAIN=${M14_MAIN:-$HOME/XAI/ecg-xai-audit}
WT=${M14_WT:-$HOME/XAI/wt-m14}
STATE=${M14_STATE:-$HOME/XAI/ecgxai-upload/m14_state.tar.gz}
XFER=${M14_XFER:-$HOME/ondemand/xfer}
BRANCH=origin/feat/m14-final
LOG=$HOME/XAI/m14_chain.log
mkdir -p "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1
log() { echo "[m14_chain] $(date -Iseconds) $*"; }
die() { log "STOP: $*"; exit 2; }
export UV_NO_SYNC=1 PYTHONPATH=$WT/src DEVICE=cuda   # worktree code wins over the editable install of $MAIN
PY="$MAIN/.venv/bin/python"
R1=resnet1d_wang_superdiag_s0_597f401
STAGES=$WT/results/dgx_stages
done_step() { [[ -f "$STAGES/chain_$1.done" ]]; }
mark() { mkdir -p "$STAGES"; date -Iseconds > "$STAGES/chain_$1.done"; }

# ---- a) worktree, results/, manifest ----
if [[ ! -d $WT ]]; then
  log "a) worktree $WT at $BRANCH"
  git -C "$MAIN" fetch -q origin
  git -C "$MAIN" worktree add --detach "$WT" "$BRANCH"
  git -C "$WT" rev-parse HEAD > "$WT/.m14_chain_sha"
fi
cd "$WT"
[[ -f .m14_chain_sha ]] || die "$WT exists but was not created by this chain (.m14_chain_sha missing)"
[[ "$(git rev-parse HEAD)" == "$(cat .m14_chain_sha)" ]] || die "worktree HEAD moved since the first run"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || die "worktree has modified tracked files"
log "code $(cat .m14_chain_sha) ($BRANCH at the first run)"
[[ -e data ]] || ln -s "$MAIN/data" data
[[ -e .venv ]] || ln -s "$MAIN/.venv" .venv
mkdir -p logs
if ! done_step assemble; then
  [[ -f $STATE ]] || die "$STATE missing (upload m14_state.tar.gz first)"
  [[ ! -e results ]] || die "$WT/results exists before assembly (stale outputs?): the human inspects / moves it away"
  log "a) unpacking $STATE"
  tar -xzf "$STATE" -C "$WT"
  # only the manifest's DGX-resident store files (no whole run directories: no other split of the DGX store enters)
  $PY scripts/dgx/m14_inputs_manifest.py link "$MAIN" "$WT" || die "GPU store files missing on the DGX"
  $PY scripts/dgx/m14_inputs_manifest.py only-manifest "$WT" || die "results/ holds files that are not on the manifest"
  mark assemble
fi
log "a) verifying every input against docs/m14_inputs_manifest.json"
$PY scripts/dgx/m14_inputs_manifest.py verify "$WT" || die "inputs differ from the manifest"
# recomputed development parameters (thresholds, temperature, conformal controller, ThresholdOptimizer with its fixed
# random_state) must equal docs/m14_expected_dev_params.json: discrete exactly, continuous within 1e-6
log "a) recomputing the development parameters and comparing them with docs/m14_expected_dev_params.json"
$PY scripts/dgx/m14_dev_params.py check 2>&1 | tee -a logs/m14_dev_params.log \
  || die "development parameters recomputed on the DGX differ from those fixed on the laptop"

# ---- b) frozen list (copied by the human) ----
cmp -s results/frozen_models.yaml docs/M14_frozen_models.yaml \
  || die "results/frozen_models.yaml missing or different: run  cp docs/M14_frozen_models.yaml results/frozen_models.yaml  in $WT, then relaunch"
log "b) frozen list matches docs/M14_frozen_models.yaml ($(sha256sum results/frozen_models.yaml | cut -c1-12))"

# ---- c) Q6 on probe_val, D-039 infill rule, P4.1 development summary ----
Q6=(--run $R1 --split probe_val --suite core --shuffled-run resnet1d_wang_superdiag_shuffled_s0_597f401
    --seed-runs resnet1d_wang_superdiag_s1_597f401 --arch-run xresnet1d50_superdiag_s0_597f401
    --sub-run resnet1d_wang_subdiag_s0_597f401 --device cuda --out results/xai_eval_v2)
if ! done_step q6; then
  log "c) Q6 battery v2 (all four strategies + robustness)"
  t0=$(date +%s)
  $PY scripts/run_xai_eval.py "${Q6[@]}" --strategies zero,mean,interp,infill 2>&1 | tee -a logs/q6.log
  log "c) Q6 wall time $(( $(date +%s) - t0 )) s"
  $PY - "$WT" <<'PYEOF' > results/dgx_stages/q6_decision.json
import json, re, sys
from pathlib import Path
ck = Path(sys.argv[1]) / "results/xai_eval_v2/resnet1d_wang_superdiag_s0_597f401/probe_val/_ckpt/timings.jsonl"
rows = [json.loads(l) for l in ck.read_text().splitlines() if l.strip()]
infill = sum(r["seconds"] for r in rows if re.match(r"(deletion|insertion)/[^/]+/infill/", r["key"]))
rob = sum(r["seconds"] for r in rows if r["key"].startswith("robustness/"))
keep = infill < 30 * 60  # D-039, applied mechanically
print(json.dumps({"infill_gpu_seconds": round(infill, 1), "robustness_gpu_seconds": round(rob, 1),
                  "rule": "D-039: infill kept only if its GPU time < 1800 s", "infill_kept": keep,
                  "M14_STRATEGIES": "zero,mean,interp,infill" if keep else "zero,mean,interp"}, indent=1))
PYEOF
  STRAT=$($PY -c "import json; print(json.load(open('results/dgx_stages/q6_decision.json'))['M14_STRATEGIES'])")
  if [[ $STRAT == zero,mean,interp ]]; then
    log "c) infill over 30 min: re-aggregating Q6 without infill (blocks reused from the checkpoint)"
    $PY scripts/run_xai_eval.py "${Q6[@]}" --strategies "$STRAT" 2>&1 | tee -a logs/q6.log
  fi
  $PY - "$WT" <<'PYEOF' > results/dgx_stages/q6_summary.md
import json, sys
from pathlib import Path
import pandas as pd
d = Path(sys.argv[1]) / "results/xai_eval_v2/resnet1d_wang_superdiag_s0_597f401/probe_val"
dec = json.loads((Path(sys.argv[1]) / "results/dgx_stages/q6_decision.json").read_text())
s, v = pd.read_csv(d / "summary.csv"), json.loads((d / "verdicts.json").read_text())["verdicts"]
r = s[s.check == "robustness"].pivot_table(index="method", columns="metric", values="median")
print("### Q6 (M14 chain): P4.1 development summary (probe_val, R1 s0, GPU) - for the human's review")
print(f"- infill GPU time {dec['infill_gpu_seconds']} s, robustness {dec['robustness_gpu_seconds']} s; "
      f"D-039 rule -> M14_STRATEGIES={dec['M14_STRATEGIES']}")
print("\n| method | median avg sensitivity | median LLE | P4.1 | P3.3 |\n|---|---|---|---|---|")
for m in r.index:
    print(f"| {m} | {r.loc[m, 'avg_sensitivity']:.3g} | {r.loc[m, 'lle']:.3g} | {v.get(m, {}).get('P4.1')} | "
          f"{v.get(m, {}).get('P3.3')} |")
PYEOF
  { echo; cat results/dgx_stages/q6_summary.md; } >> "$MAIN/docs/dev/DGX_STATUS.md"
  tar -czf results_q6.tar.gz results/xai_eval_v2 results/dgx_stages/q6_decision.json results/dgx_stages/q6_summary.md logs/q6.log
  mark q6
fi
STRAT=$($PY -c "import json; print(json.load(open('results/dgx_stages/q6_decision.json'))['M14_STRATEGIES'])")
log "c) M14_STRATEGIES=$STRAT (results/dgx_stages/q6_decision.json)"

# ---- d) fold-10 probe sets (no label-reading check before the unlock, D-038) ----
if ! done_step m14; then
  log "d) run_m14.sh"
  M14_STRATEGIES=$STRAT bash scripts/dgx/run_m14.sh 2>&1 | tee -a logs/dgx_run_m14.log
  mark m14
fi

# ---- e) wait for the human unlock (never created here) ----
n=0
while [[ ! -f results/FINAL_EVAL_UNLOCKED ]]; do
  (( n % 30 == 0 )) && log "e) waiting for the human to create $WT/results/FINAL_EVAL_UNLOCKED (checked every minute)"
  n=$((n + 1)); sleep 60
done
log "e) unlock flag found (created $(stat -c %y results/FINAL_EVAL_UNLOCKED))"

# ---- f) post-unlock, frozen evaluation once, tables, checks, figures ----
if ! done_step post; then
  log "f) run_m14_post_unlock.sh"
  bash scripts/dgx/run_m14_post_unlock.sh 2>&1 | tee -a logs/dgx_run_m14_post.log
  mark post
fi
if ! done_step final; then
  [[ -e results/final.partial ]] && die "results/final.partial exists (interrupted frozen evaluation): the human inspects it"
  if [[ ! -d results/final ]]; then
    log "f) frozen final evaluation (once, --device cuda)"
    make final-eval PY="$PY" FINAL_ARGS="--device cuda" 2>&1 | tee -a logs/final_eval.log
  fi
  [[ -f results/final/MANIFEST.json ]] || die "results/final/MANIFEST.json missing after the frozen evaluation"
  mark final
fi
if ! done_step outputs; then
  $PY scripts/make_tables.py --final 2>&1 | tee -a logs/final_tables.log
  $PY scripts/make_dev_figures.py --final probe_test 2>&1 | tee -a logs/final_figures.log || log "f) figures: see logs/final_figures.log"
  set +e; $PY scripts/check_outputs.py --area final 2>&1 | tee logs/check_outputs_final.log; rc=${PIPESTATUS[0]}; set -e
  echo "$rc" > results/dgx_stages/check_outputs_final.rc
  mark outputs
fi
rc=$(cat results/dgx_stages/check_outputs_final.rc)
log "f) check_outputs --area final exit $rc"

# ---- g) bundle for the portal download ----
mkdir -p "$XFER"
items=(results/final results/dgx_stages results/frozen_models.yaml logs .m14_chain_sha)
for p in results/tables results/figures_final results_q6.tar.gz results_m14.tar.gz results_m14_post.tar.gz; do
  [[ -e $p ]] && items+=("$p")
done
cp "$MAIN/docs/dev/DGX_STATUS.md" results/dgx_stages/DGX_STATUS_snapshot.md
tar -czf "$XFER/results_final.tar.gz.tmp" "${items[@]}" && mv "$XFER/results_final.tar.gz.tmp" "$XFER/results_final.tar.gz"
(cd "$XFER" && sha256sum results_final.tar.gz > SHA256SUMS)
log "g) $XFER/results_final.tar.gz ($(du -h "$XFER/results_final.tar.gz" | cut -f1)), SHA256SUMS written"
log "M14 CHAIN DONE (check_outputs exit $rc)"
exit "$rc"
