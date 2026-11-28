# DGX queue (written by the laptop session on branch feat/m10-m12-analysis; read on the DGX with `git fetch`)

Run AFTER `scripts/dgx/run_all.sh` has finished (its 4 stages are the first priority). Run the stages in order, one
at a time, from `<DGX_HOME>/XAI/ecg-xai-audit` with `.venv/bin/python` (never `uv run`, which would reinstall CPU torch).
Each stage says whether it needs code from this branch; if it does:
`git fetch origin feat/m10-m12-analysis && git checkout --detach origin/feat/m10-m12-analysis` (detached, read-only;
`git checkout master` afterwards). Every output records sha / torch / CUDA / GPU / device (`runtime`). After each
stage, add it to results_dgx.tar.gz: `bash scripts/dgx/bundle_extra.sh` (Q2+) or the tar line given in the stage.
Status updates go to docs/dev/DGX_STATUS.md on master (DGX session). Fold 10 / probe_test* is never used here.

## Q0. Upload (human, once): `ckpt2.tar.gz`
`<WINDOWS_DOWNLOADS>/ecgxai-dgx\ckpt2.tar.gz` (17.6 MB) -> `<DGX_HOME>/XAI/ecgxai-upload/`. Contents: R1 s2, s3, s4 and
the six R9 runs (rho 0 / 0.5 / 0.9 x seeds 0-1), sha 597f401, with results/ckpt2_manifest.sha256.
```bash
cd <DGX_HOME>/XAI/ecg-xai-audit && tar -xzf <DGX_HOME>/XAI/ecgxai-upload/ckpt2.tar.gz --skip-old-files && sha256sum -c --quiet results/ckpt2_manifest.sha256 && echo ckpt2-ok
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

## Q2. IG-baseline selection by the pre-declared rule (D-030 + D-032) — needs: run_all stage (d); code: branch
```bash
git fetch origin feat/m10-m12-analysis && git checkout --detach origin/feat/m10-m12-analysis
.venv/bin/python scripts/select_ig_baseline.py      # -> results/xai_eval/<R1 s0>/probe_val/ig_baseline_selection.json
```
Output: winner (ig_zero | ig_lowpass | ig_normbeat), whether it passes P3.6, the mean-only robustness check.
Seconds. Post the printed JSON line in docs/dev/DGX_STATUS.md.

## Q3. Global explanations + lead ranking (M8) — needs: Q1 (R1 s2 maps), Q2; code: branch
```bash
IGB=$(.venv/bin/python -c "import json,glob; print(json.load(open(glob.glob('results/xai_eval/*/probe_val/ig_baseline_selection.json')[0]))['main']['winner'][3:])")
.venv/bin/python scripts/run_global.py --runs resnet1d_wang_superdiag_s0_597f401,resnet1d_wang_superdiag_s1_597f401,resnet1d_wang_superdiag_s2_597f401 \
  --ig-baseline "$IGB" --only profiles,pfi,ablation,sensitivity,ranking --device cuda
bash scripts/dgx/bundle_extra.sh
```
Output: results/global/<run>/{cohort_profile.npz, pfi.csv, wave_ablation.csv, group_wave_ablation.csv,
sensitivity_profile.csv}, results/global/lead_ranking.json (written once), status.json. The glass-box agreement part
runs on the laptop (glass-box models live there). Estimate: IG in independent-lead space on 500 rank_val records x 5
classes dominates — about 2-4x stage (c)'s IG time for one run; PFI / ablations are forward passes (minutes).

## Q4. R5 XAI-subset ROAR runs (P8.1) — needs: Q3 (lead_ranking.json); code: branch
```bash
.venv/bin/python scripts/make_r5_xai_configs.py     # configs (untracked) + configs/train/grid/queues/r5_xai.txt
grep -v '^#' configs/train/grid/queues/r5_xai.txt | while read cfg seed; do
  .venv/bin/python scripts/train.py --config "$cfg" --seed "$seed" --device cuda; done
bash scripts/dgx/bundle_extra.sh
```
Up to 4 runs (k = 1, 2, 3, 6; a subset identical to a clinical / random one is not retrained and is listed in
configs/train/grid/queues/r5_xai_identical.json). Estimate: ~4-8 min per run (R5 runs took 4-5 min on a T4).
Note: these runs carry the branch sha, not 597f401; they are compared with the 597f401 R5 runs on the same val_a.

## Q5. Salience vs reliance on the six R9 models (P7) — needs: ckpt2; code: branch
```bash
.venv/bin/python scripts/run_reliance.py --sha 597f401 --methods course --device cuda
bash scripts/dgx/bundle_extra.sh
```
Output: results/reliance/<R9 run>/probe_val.parquet (resumes per run), results/reliance/summary.json (per rho x seed,
per-seed P7 verdicts and the D-036 conjunctive pooled verdict; use the branch code at or after the D-036 commit). Estimate: 8
course methods on 125 records for 6 models, about 6x stage (c) for one run minus Grad-CAM-free savings (1-3 h).

## Q6. Core battery v2 on probe_val: P4.1 robustness + infill strategy (D-039) — needs: nothing new; code: branch feat/m14-final
```bash
cd <DGX_HOME>/XAI/wt-feat && git fetch origin && git checkout --detach origin/feat/m14-final
R1=resnet1d_wang_superdiag_s0_597f401
PYTHONPATH=$PWD/src <DGX_HOME>/XAI/ecg-xai-audit/.venv/bin/python scripts/run_xai_eval.py --run $R1 --split probe_val --suite core \
  --shuffled-run resnet1d_wang_superdiag_shuffled_s0_597f401 --seed-runs resnet1d_wang_superdiag_s1_597f401 \
  --arch-run xresnet1d50_superdiag_s0_597f401 --sub-run resnet1d_wang_subdiag_s0_597f401 --device cuda \
  --out results/xai_eval_v2 2>&1 | tee logs/q6.log
tar -czf results_q6.tar.gz results/xai_eval_v2 logs/q6.log
```
Input: the GPU store of stage (c) (results/xai). Output: results/xai_eval_v2/<R1 s0>/probe_val/ (the stage-d checks plus
`robustness` = LLE and average sensitivity, P4.1, and the `infill` strategy in deletion / insertion, P3.1-P3.3); the
stage-d output in results/xai_eval stays untouched. Measure and record in DGX_STATUS: wall time of the infill blocks
(deletion + insertion, all methods; e.g. from the mtimes of the checkpoint blocks under the battery's _ckpt
directory, paths deletion/*/infill and insertion/*/infill) and of the robustness check separately (D-039: infill
stays only if < 30 min GPU). That time sets M14_STRATEGIES for run_m14.sh (zero,mean,interp,infill or zero,mean,interp).
Estimate: stage (d) 16 min + infill ~5-10 min + robustness (20 noisy copies x 11 methods x 125 records, ~3x the MPRT
cost) ~30-60 min.

## Download
`results_dgx_extra.tar.gz` (repo root), rebuilt by bundle_extra.sh after Q3-Q5; Q1 has its own results_q1.tar.gz; Q6
writes results_q6.tar.gz.
