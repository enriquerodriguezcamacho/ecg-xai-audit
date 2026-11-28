# M14 on the DGX: human runbook (D-043)

The whole final chain (Q6, M14 on the fold-10 probe sets, post-unlock, frozen evaluation) runs on the DGX through
`scripts/dgx/m14_chain.sh`. Only one bundle comes back. Claude never creates the unlock flag and never launches the
chain; you do both by hand.

## 0. What you need
- Upload: `<WINDOWS_DOWNLOADS>/m14_state.tar.gz`. It is 340 946 157 bytes (325 MiB) and has sha256
  `376ba743a99da34ba44ca25252a8d870016ddea5ace1cf47faf4c81a51fa6fdb`. It holds the 42 frozen runs, glass-box,
  probe ids, lead ranking, IG-baseline selection, R9 val_a population terms and train stats. It has no fold-10 file
  and no attribution maps.
- On the DGX: `<DGX_HOME>/XAI/ecg-xai-audit`. It must have the data cache and the GPU attribution store of the development
  probe sets, which are already there from run_all and Q1. It also needs network access to GitHub to fetch the
  branch.

## 1. Upload and check (DGX terminal)
Upload `m14_state.tar.gz` to `<DGX_HOME>/XAI/ecgxai-upload/` in the portal, then check it:
```bash
sha256sum <DGX_HOME>/XAI/ecgxai-upload/m14_state.tar.gz   # must print 376ba743a99da34ba44ca25252a8d870016ddea5ace1cf47faf4c81a51fa6fdb
```

## 2. First launch (it stops at step b, which is expected)
```bash
git -C <DGX_HOME>/XAI/ecg-xai-audit fetch origin
git -C <DGX_HOME>/XAI/ecg-xai-audit show origin/feat/m14-final:scripts/dgx/m14_chain.sh > <DGX_HOME>/XAI/m14_chain.sh
tmux new -s m14 'bash <DGX_HOME>/XAI/m14_chain.sh; exec bash'
```
This first run:
- creates the worktree `<DGX_HOME>/XAI/wt-m14` and records its sha in `.m14_chain_sha`;
- unpacks the upload;
- hard-links the GPU store;
- verifies every input against `docs/m14_inputs_manifest.json`;
- recomputes the development parameters and stops if they differ from `docs/m14_expected_dev_params.json`. These
  are the val_a thresholds of the 42 runs, the temperature and conformal controller of R1 s0, and the
  ThresholdOptimizer of R1 s0-s2 with `random_state` 0. Discrete values must match exactly and continuous ones within
  1e-6. The log is `logs/m14_dev_params.log`;
- stops with "results/frozen_models.yaml missing".

Log: `<DGX_HOME>/XAI/m14_chain.log`.

## 3. Freeze the model list (your manual step), then relaunch
```bash
cd <DGX_HOME>/XAI/wt-m14 && cp docs/M14_frozen_models.yaml results/frozen_models.yaml
tmux new -s m14 'bash <DGX_HOME>/XAI/wt-m14/scripts/dgx/m14_chain.sh; exec bash'
```
The chain now runs without stopping:
1. Q6 on probe_val, estimated 30-60 min. It applies the D-039 infill rule and writes `results/dgx_stages/q6_decision.json`.
2. `run_m14.sh`, about 1.5-2 h.
3. It then waits, checking every minute, for the unlock flag.

You can detach with `Ctrl-b d`. If the chain is interrupted, relaunching the same command resumes it.

## 4. Review before unlocking
- Q6 and the P4.1 development summary: `<DGX_HOME>/XAI/wt-m14/results/dgx_stages/q6_summary.md`. The same text is appended
  to `<DGX_HOME>/XAI/ecg-xai-audit/docs/dev/DGX_STATUS.md`; the DGX session commits it.
- The infill decision: `<DGX_HOME>/XAI/wt-m14/results/dgx_stages/q6_decision.json`.
- The M14 stages: `ls <DGX_HOME>/XAI/wt-m14/results/dgx_stages/` should show `m14_xai.done`, `m14_battery.done` and
  `m14_reliance.done`. Also check the end of `<DGX_HOME>/XAI/m14_chain.log`.

If anything is wrong, do not unlock: stop the chain with `tmux kill-session -t m14` and tell Claude.

## 5. Unlock (only you, in a DGX terminal)
```bash
touch <DGX_HOME>/XAI/wt-m14/results/FINAL_EVAL_UNLOCKED
```
Within a minute the chain runs, in order:
1. `run_m14_post_unlock.sh` (random logit);
2. the frozen evaluation, once, on the GPU;
3. `make_tables --final`, `check_outputs --area final` and the fold-10 probe-set figures;
4. the bundle.

It ends with "M14 CHAIN DONE".

## 6. Download and import (laptop)
Download `<DGX_HOME>/ondemand/xfer/results_final.tar.gz` and `<DGX_HOME>/ondemand/xfer/SHA256SUMS` from the portal into one folder,
for example `<WINDOWS_DOWNLOADS>/m14_final\`. Then run, in WSL:
```bash
cd ~/ecg-xai-audit && uv run python scripts/import_final.py <WINDOWS_DOWNLOADS>/m14_final
```
The import does the following:
- verifies SHA256SUMS and the bundle's frozen list;
- checks `results/final/MANIFEST.json` against every file;
- merges everything into `results/` without overwriting anything;
- prints the `check_outputs --area final` summary and the Q6 decision, and records them in
  `results/repro/import_final.json`.
