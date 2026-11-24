# DGX status (D-035) — written by the DGX execution session

Machine: ICAI DGX, NVIDIA H200 MIG 1g.18gb slice (16.0 GiB), driver 580.196.07, CUDA 13.0.
Code: master f915f36 (SHA.txt). torch **2.14.1+cu130** (2.15.0 has no cu130 wheel -> highest < 2.16 on cu130,
logged deviation allowed by D-035), `torch.cuda.is_available()` True.

## Stages
| Stage | Status | Start | End | Wall time | Peak GPU mem | Notes |
|---|---|---|---|---|---|---|
| bootstrap | ok | 20:56 | 21:22 | 26 min (try 2: 25 min, mostly PTB-XL download + cache) | — | try 1 failed (Fixes 1); cache matches the manifest |
| a smoke | failed twice (Fixes 2, 3), fixed, relaunched | 21:22 | | | | try 2: CUDA tests 26 passed, 5-pair XAI ok on 4 models, battery crashed in random_logit |
| b r4b | pending | | | | | |
| c xai | pending | | | | | |
| d battery | pending | | | | | |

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
- Pre-existing, not touched: `make lint` fails at f915f36 on tests/unit/test_electrode_noise.py (I001 import order);
  the changed files pass ruff check / format.

## Blockers
None.

## Result bundles
| Bundle | Path | Size |
|---|---|---|
