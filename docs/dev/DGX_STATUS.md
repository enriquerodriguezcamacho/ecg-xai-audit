# DGX status (D-035) — written by the DGX execution session

Machine: ICAI DGX, NVIDIA H200 MIG 1g.18gb slice (16.0 GiB), driver 580.196.07, CUDA 13.0.
Code: master f915f36 (SHA.txt). torch **2.14.1+cu130** (2.15.0 has no cu130 wheel -> highest < 2.16 on cu130,
logged deviation allowed by D-035), `torch.cuda.is_available()` True.

## Stages
| Stage | Status | Start | End | Wall time | Peak GPU mem | Notes |
|---|---|---|---|---|---|---|
| bootstrap | ok | 20:56 | 21:22 | 26 min (try 2: 25 min, mostly PTB-XL download + cache) | — | try 1 failed (Fixes 1); cache matches the manifest |
| a smoke | **ok** (try 5, code 09a2650) | 21:42 | 21:47 | 6 min (CUDA tests 2 min, 5-pair XAI x4 models, battery plain + cut/resume) | not measured (sampler broken until 21:48) | CUDA tests 38 passed; compare_battery: 12 tables, 0 differences |
| b r4b | **ok** | 21:48 | 22:24 | 36 min (22 s/epoch x 100) | 2.2 GiB (nvidia-smi, 10 s samples) | run resnet1d_wang_superdiag_shuffled_memorize_s0_09a2650; last ckpt epoch 100; train loss 0.58 -> 0.11 (memorises; R4 stayed at 0.54); val_a macro AUROC 0.466 [0.441, 0.492] (exploratory, D-031) |
| c xai | **ok** | 22:24 | 22:31 | 7 min (R1 s0 1.4 min, R1 s1 1.4 min, R3 s0 3.0 min, R2 s0 1.0 min) | 1.9 GiB | 45 stores (4 runs x 11 methods + check); check_outputs: 41 PASS, 4 FAIL = P3.6 completeness results, not errors: ig_zero on R1 s0 (7/125 samples >= 0.01), R2 s0 (5/90), R3 s0 (22/125); ig_lowpass on R3 s0 (23/125). ig_normbeat passes on all 4 runs |
| d battery | **ok** | 22:31 | 22:50 | 19 min (core 16 min, R4b label randomisation 3 min) | 2.1 GiB | core: 12 checks, 0 not run -> results/xai_eval/<R1 s0>/probe_val; exploratory R4b label check: 1 check -> results/xai_eval_r4b/ |
| **run_all.sh** | **ALL STAGES DONE, EXIT 0** | 21:42 | 22:50 | 68 min (final launch) | 2.2 GiB | markers smoke, r4b, xai, battery |
| Q2 IG-baseline selection | **ok** (worktree, branch 01461dd) | 22:52 | 22:52 | 2 s | — | see Queue below |
| Q0 ckpt2 | **ok** | 23:45 | 23:45 | seconds | — | uploaded by the human; 72 files, `sha256sum -c results/ckpt2_manifest.sha256` OK |
| Q1 R1 s2-s4 maps + P5.2 seeds | **ok** (master 87cc72f) | 23:45 | 23:50 | 4.4 min (80 s per run + 12 s seed check) | 1.7 GiB | EXIT 0; logs/q1.log |
| Q3 global + lead ranking | **ok** (worktree, branch 1f5de3d) | 23:50 | 23:54 | 3.3 min (+ bundle) | 1.6 GiB | EXIT 0; IG baseline lowpass (Q2); not run: {}; <DGX_HOME>/XAI/wt-feat/logs/q3.log |
| Q4 R5 XAI-subset runs | **ok** (worktree, branch 1f5de3d) | 23:55 | 00:03 | 8.5 min (k1 5.7 min, k6 2.7 min) | 5.2 GiB | EXIT 0; 2 runs trained, 2 not retrained (identical subsets); <DGX_HOME>/XAI/wt-feat/logs/q4.log |
| Q5 R9 reliance | **ok** (worktree, branch 1f5de3d) | 00:04 | 00:12 | 7.4 min (6 models) | 1.6 GiB | EXIT 0; results/reliance/<R9 run>/probe_val.parquet + summary.json (partial false); <DGX_HOME>/XAI/wt-feat/logs/q5.log |
| **Queue** | **all stages done** (Q0-Q5), queue file unchanged at 1f5de3d (00:12) | | | | | nothing running on the GPU |

## Fixes / incidents
- 20:56 bootstrap try 1 failed (`ModuleNotFoundError: torch._compile`): while bootstrap.sh installed the cu130
  torch, the Claude Code Stop hook ran `make test` (`uv run`), which re-synced the venv to uv.lock (torch 2.15.0+cpu)
  in the middle of the install. Fix without code change: `UV_NO_SYNC=1` in the git-ignored
  `.claude/settings.local.json`, so hooks / `make` never re-sync the DGX venv (and never swap the CUDA torch back to
  CPU under a running job). Bootstrap re-run (idempotent). Log of try 1: logs/dgx_bootstrap_try1.log.

- 21:23 stage a failed: tests/unit/test_device.py, 8 CUDA-vs-CPU tests (saliency, ixg, IG x3, smoothgrad, occlusion,
  metrics). Cause: cuDNN allows TF32 by default on the H200 (`torch.backends.cudnn.allow_tf32 = True`). Measured on
  the toy model (max rel. diff GPU vs CPU): with TF32 saliency 6.3e-2, ixg 2.2e-2, ig_zero / ig_normbeat 2.1e-2,
  smoothgrad 1.1e-2, occlusion 6.4e-3, ig_lowpass 2.7e-3, gradcam1d 2.2e-4; without TF32 all <= 3.1e-5.
  Fix (numerical, not methodological: restores the plain fp32 the models were trained in on T4 and that the CPU
  uses; D-035 tolerances unchanged): `ecgxai.utils.disable_tf32()` (cudnn + matmul TF32 off) on import of
  ecgxai.utils and in `seed_everything` / `resolve_device`; test `test_tf32_is_off_after_import_and_resolve`.
  test_device.py 26 passed on cuda; `make test` exit 0 (278 passed). Commit b63eca1. Suggest a D-row in the
  main session (TF32 off for every CUDA run, including R4b training).
- 21:30 stage a try 2: CUDA tests 26 passed; 5-pair `make xai` ok on R1 s0, R1 s1, R3 s0, R2 s0; battery crashed:
  `random_logit` did `np.asarray(targets)` on a CUDA tensor (TypeError: can't convert cuda:0 device type tensor to
  numpy). Fix (device plumbing only): targets moved to CPU before numpy; new CUDA test
  `test_cuda_random_logit_matches_cpu`. test_device.py 27 passed on cuda; `make test` exit 0 (279 passed).
  Commit: see the git log (`M7-M12: DGX: random_logit ...`).
- 21:33 stage a try 3: plain and checkpointed 5-pair batteries both complete (12 checks, 0 not run), but
  compare_battery found 2 differences: label.parquet and mprt.parquet, column spearman_signed (spearman_abs too,
  within assert_frame_equal's rtol); max |diff| 5.5e-7, only in the checks that recompute gradient maps. Not the
  checkpoint logic: two identical GPU calls of saliency / ixg / IG / smoothgrad differ by ~1e-10 because the
  XAI / eval / global scripts never switched on the SPEC §6 deterministic flags (only training's seed_everything
  does); with them, every explainer is bit-identical run to run (measured). Fix (reproducibility, SPEC §6;
  no criterion or tolerance changed; CPU path unchanged): `resolve_device("cuda")` sets CUBLAS_WORKSPACE_CONFIG,
  `use_deterministic_algorithms(True)`, cudnn deterministic, no benchmark (called before any model.to in run_xai,
  run_xai_eval, run_global). New CUDA test `test_cuda_explainers_are_bit_reproducible` (11 methods).
  test_device.py 38 passed on cuda; `make test` exit 0 (290 passed). The try-3 smoke outputs were moved (not
  deleted) to results/_smoke_dgx_try3_nondeterministic/ so the smoke recomputes from scratch.
- 21:40 stage a try 4: CUDA tests 38 passed; real-model `make xai` crashed at once: `adaptive_max_pool2d_backward_cuda
  does not have a deterministic implementation` (resnet1d_wang / xresnet1d50 concat pooling; the toy model of the
  test did not hit it). Fix: `use_deterministic_algorithms(True, warn_only=True)` in resolve_device("cuda"). With
  output size 1 the pooling windows do not overlap, so the scatter cannot collide; measured on the real R1 s0 and
  R3 s0 checkpoints: saliency, ixg, ig_zero, smoothgrad, gradcam1d, occlusion bit-identical across two GPU calls.
  test_device.py 38 passed; `make test` exit 0 (290 passed).
- Clarification on the cut-and-resume check (try 3 failed, try 5 passed), asked by the human at 22:05: what changed
  is **determinism, not a tolerance**. Fixes 4 and 5 (c154379, 09a2650) only touch `resolve_device("cuda")` in
  src/ecgxai/utils.py: `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True, warn_only=True)`,
  `cudnn.deterministic = True`, `cudnn.benchmark = False` (plus TF32 off, fix 2). scripts/dgx/compare_battery.py is
  unchanged since f915f36 (no commit touches it): it still requires identity through `pd.testing.assert_frame_equal`
  with its defaults (rtol 1e-5, atol 1e-8, NaN equal) and identical verdicts; no tolerance was added or relaxed,
  and the D-035 CPU-vs-GPU tolerances are untouched. Reason: try 3 differed by up to 5.5e-7 (spearman_signed in
  label / mprt) because CUDA backward passes were not bit-reproducible without the SPEC §6 flags; with the flags the
  maps are bit-identical run to run (measured on the toy model and on the real R1 s0 / R3 s0 checkpoints), and try 5
  gave 0 differences. Caveat: `warn_only=True` lets the one op without a flagged-deterministic CUDA backward
  (AdaptiveMaxPool1d, output size 1) run with its standard kernel; it is deterministic in practice here (no
  overlapping windows), which the bit-identity measurements and the try-5 check confirm.
- Pre-existing, not touched: `make lint` fails at f915f36 on tests/unit/test_electrode_noise.py (I001 import order);
  the changed files pass ruff check / format.

## Provenance notes
- Runs record `git_sha` from HEAD when each script starts: stage b R4b carries 09a2650; stage c / d outputs carry
  later master shas (e.g. the battery a0f1bdd) because DGX_STATUS commits landed on master while run_all ran. Those
  commits touch only docs/dev/DGX_STATUS.md (`git diff --stat 09a2650 a0f1bdd -- src scripts tests configs` empty), so
  the code is identical to 09a2650.
- Queue stages run from the worktree <DGX_HOME>/XAI/wt-feat (detached at origin/feat/m10-m12-analysis) with
  `PYTHONPATH=<DGX_HOME>/XAI/wt-feat/src .venv/bin/python` (overrides the editable install of master); data/, results/ and
  .venv are symlinks to the main repo, logs/ is the worktree's own (logs/q2_select_ig_baseline.log). The branch
  contains every DGX fix (merged master up to 742d450). The master checkout was not changed.

## Queue (docs/dev/DGX_QUEUE.md on origin/feat/m10-m12-analysis, read 22:51)
- Q2 done: `{"winner": "ig_lowpass", "passes_P3.6": true, "winner_changes_with_mean_only": false}`. P3.1 scores
  ({interp, mean}): ig_zero 4.420 (P3.6 fail -> not eligible), ig_lowpass 4.314 (pass), ig_normbeat 3.011 (pass);
  mean-only: 7.278 / 6.964 / 5.042, same winner. Output results/xai_eval/<R1 s0>/probe_val/ig_baseline_selection.json.
- Q1 done: P5.2 (seed stability over R1 s0-s4) — stable: saliency, smoothgrad, occlusion, ig_lowpass, random,
  input, edge; not stable: ixg, ig_zero, ig_normbeat, gradcam1d (results/xai_eval_seeds/<R1 s0>/probe_val/verdicts.json).
- Q3 done: results/global/lead_ranking.json (new, R1 s0, rank_val n 500, IG lowpass, partial false): ranking
  II, I, V2, V1, V3, V5, V4, V6 (mean |contribution| 4.61, 3.42, 2.52, 2.02, 1.78, 1.75, 1.70, 1.28); profiles for
  R1 s0-s2, PFI / wave ablation / sensitivity for R1 s0.
- Q4 done (make_r5_xai_configs from lead_ranking.json): k1 = {II} -> resnet1d_wang_superdiag_leads_xai_k1_s0_1f5de3d,
  val_a macro AUROC 0.8654 [0.8505, 0.8802] (best epoch 26); k6 = top-6 of the ranking ->
  resnet1d_wang_superdiag_leads_xai_k6_s0_1f5de3d, 0.9373 [0.9282, 0.9465] (best epoch 14). Not retrained (listed in
  configs/train/grid/queues/r5_xai_identical.json): k2 {I, II} = leads_clin_k2, k3 {I, II, V2} = leads_clin_k3.
  Configs are untracked in the worktree and shipped in results_dgx_extra.tar.gz.
  Harmless warning: at the start of each Q4 run, 4 `CUDACachingAllocator ... OOM ... trying to allocate 17330864128
  bytes` lines (caught; consistent with cuDNN probing a convolution algorithm with a 17 GB workspace and falling back);
  training proceeds normally (no traceback, EXIT 0). Not seen in R4b / XAI / battery / global.
- Q5 done: median |dlogit| with vs without the LL spike / CD AUROC change, per R9 run: rho 0: 0.169 / -0.0009 (s0),
  0.153 / -0.0017 (s1); rho 0.5: 1.947 / +0.0176, 2.256 / +0.0249; rho 0.9: 5.734 / +0.0793, 8.008 / +0.0915. The
  pooled P7 verdict is left to the laptop session (rule for combining the two seeds per rho still open, per queue).
- Worktree moved to the branch head 1f5de3d before Q3 (queue file unchanged; contains master up to 87cc72f).

## Blockers
None (ckpt2.tar.gz arrived ~23:44; Q0 -> Q1 -> Q3 -> Q4 -> Q5 continue).

## Result bundles
| Bundle | Path | Size |
|---|---|---|
| after stage a | <DGX_HOME>/XAI/ecg-xai-audit/results_dgx.tar.gz (cumulative, rebuilt after each stage) | 8.1 MB (21:47); 10 MB after stage b (22:24); 191 MB after stage c (22:31) |
