# DGX queue (written by the laptop session on branch feat/m10-m12-analysis; read on the DGX with `git fetch`)

Run AFTER `scripts/dgx/run_all.sh` has finished (its 4 stages are the first priority). Run the stages in order, one
at a time, from `~/XAI/ecg-xai-audit` with `.venv/bin/python` (never `uv run`, which would reinstall CPU torch).
Each stage says whether it needs code from this branch; if it does:
`git fetch origin feat/m10-m12-analysis && git checkout --detach origin/feat/m10-m12-analysis` (detached, read-only;
`git checkout master` afterwards). Every output records sha / torch / CUDA / GPU / device (`runtime`). After each
stage, add it to results_dgx.tar.gz: `bash scripts/dgx/bundle_extra.sh` (Q2+) or the tar line given in the stage.
Status updates go to docs/DGX_STATUS.md on master (DGX session). Fold 10 / probe_test* is never used here.

## Q0. Upload (human, once): `ckpt2.tar.gz`
`C:\Users\pekik\Downloads\ecgxai-dgx\ckpt2.tar.gz` (17.6 MB) -> `~/XAI/ecgxai-upload/`. Contents: R1 s2, s3, s4 and
the six R9 runs (rho 0 / 0.5 / 0.9 x seeds 0-1), sha 597f401, with results/ckpt2_manifest.sha256.
```bash
cd ~/XAI/ecg-xai-audit && tar -xzf ~/XAI/ecgxai-upload/ckpt2.tar.gz --skip-old-files && sha256sum -c --quiet results/ckpt2_manifest.sha256 && echo ckpt2-ok
```

## Q1. XAI maps for R1 s2-s4 + seed stability over R1 s0-s4 (P5.2) — needs ckpt2; code: master is enough
Why: PREREGISTRATION P5.2 uses R1 seeds 0-4; run_all.sh computes maps for s0 and s1 only.
```bash
for s in 2 3 4; do .venv/bin/python scripts/run_xai.py --run resnet1d_wang_superdiag_s${s}_597f401 --methods course,controls --split probe_val --device cuda; done
.venv/bin/python scripts/run_xai_eval.py --run resnet1d_wang_superdiag_s0_597f401 --split probe_val --suite core --only seed \
  --seed-runs resnet1d_wang_superdiag_s1_597f401,resnet1d_wang_superdiag_s2_597f401,resnet1d_wang_superdiag_s3_597f401,resnet1d_wang_superdiag_s4_597f401 \
  --device cuda --out results/xai_eval_seeds
tar -czf results_q1.tar.gz results/xai/resnet1d_wang_superdiag_s{2,3,4}_597f401 results/xai_eval_seeds logs
```
Input: results/runs/resnet1d_wang_superdiag_s{2,3,4}_597f401 (ckpt2), the frozen probe sets. Output:
results/xai/<run>/<method>/probe_val.npz (x3 runs x 11 methods), results/xai_eval_seeds/.../seed.parquet + verdicts.json.
Estimate: the same as stage (c) of run_all.sh for one resnet run (R1 s0), times 3; the seed check is cheap (store only).
