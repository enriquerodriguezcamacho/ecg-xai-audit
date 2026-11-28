# Milestones

How to run each milestone: start a fresh session (`/clear` or a new `claude`), switch to plan mode (Shift+Tab until
plan mode is shown), paste the kickoff prompt, review and correct the plan, approve, let Claude implement, require the
verification output, ask for the `spec-reviewer` subagent on the diff, then run `/milestone-handoff M<k>` yourself.
Every kickoff prompt assumes CLAUDE.md is loaded automatically. Days and tiers follow the plan in docs/dev/PROGRESS.md.

Tiers: Tier 0 secures every rubric item on validation data by the end of day 6 (gate G4). Tier 1 makes the audit
complete. Tier 2 and 3 are optional. Cut rule when late: drop Tier 3, then Tier 2 (except the static gallery), then
move straight to M14.

CPU queue (sequential on the laptop, WSL2; D-007/D-008; see the run-experiment skill; early stopping on every run except R4):
from day 3 (after G2): R1 s0, R4, R2 s0, R3 s0, R1 s1-2, R9 (rho 0 and 0.9, s0), R5 clinical and random subsets
(k = 1, 2, 3, 6; 1 seed) and R5 k=8 ([I, II, V1-V6]);
from day 4 (after M8): R5 XAI subsets (k = 1, 2, 3, 6; 1 seed), R1 s3-4, R2 s1-2, R3 s1-2;
from day 6 (Tier 1): R6, R7, R9 (rest); then, only if the budget allows, level 2: R8, R10.
If the M5 cost estimate exceeds the budget, the cut rule of M5 decides what leaves this queue.

---
## M0 — Repository bootstrap and environment (Day 1, Tier 0)
Goal: installable package, pinned environment, CI, test markers, library smoke tests.
Files: pyproject.toml, uv.lock, Makefile (complete the kit skeleton), src/ecgxai/__init__.py, src/ecgxai/utils.py,
tests/conftest.py (markers `slow`, `data`; data tests skip when data/processed is absent), tests/unit/test_smoke_libs.py,
docs/decisions.md (day-1 rows), ruff configuration in pyproject.toml.
Interfaces: `ecgxai.__version__`; `seed_everything(seed: int) -> None`.
Acceptance: `uv sync --frozen` works on Python 3.12 with the pins of SPEC §1; torchvision pin and CPU-index syntax
recorded in docs/decisions.md; the smoke test runs one tiny call each of captum (Saliency on a 2-layer Conv1d), zennit
(EpsilonPlusFlat on the same net), interpret-core (EBM fit on 50 rows), fairlearn (MetricFrame), mapie
(MultiLabelClassificationController construction), wfdb (import); CI green on push.
Verification: `make lint && make test && uv run python -c "import ecgxai; print(ecgxai.__version__)"`
Out of scope: data download, models, any src/ module beyond utils.
Kickoff prompt:
> Milestone M0 in docs/MILESTONES.md. Read docs/dev/PROGRESS.md and docs/SPEC.md §1. The repo currently contains only the kit
> (CLAUDE.md, docs/, .claude/, Makefile skeleton, CI). Plan: pyproject.toml with the pins of SPEC §1 (resolve torchvision
> for torch 2.15.0 and the uv CPU-index syntax; record both in docs/decisions.md), uv.lock, package skeleton
> src/ecgxai/ with utils.seed_everything, pytest markers in tests/conftest.py, and tests/unit/test_smoke_libs.py.
> Do not write code until I approve the plan. If a library fails its smoke test, stop and report the exact error and
> version instead of working around it. Out of scope: data and models. Done = `make lint && make test` and the
> version print pass; paste the full output.

---
## M1 — Data download and day-1 data checks (Day 1, Tier 0)
Goal: raw data in place and verified; lead order, sex coding, limb identities, subclasses, fiducials and quality text
checked and recorded.
Files: scripts/download_data.sh, scripts/data_checks.py, src/ecgxai/leads.py (only LEADS, LIMB, INDEPENDENT,
derive_limb, limb_residual_uv), src/ecgxai/data/__init__.py, tests/unit/test_leads_basic.py, tests/data/test_lead_order.py.
Interfaces: SPEC §2.2 and the listed part of SPEC §3.
Acceptance: SHA256 check passes; results/checks/data_checks.json contains every key of SPEC §2.2; reading 100 records
with wfdb and reordering by `sig_name` gives III within 20 µV p99 of II - I (or the test documents the measured value
and fails loudly); docs/decisions.md day-1 rows filled for data items; PTB-XL+ file names recorded.
Verification: `make data && make checks && cat results/checks/data_checks.json && uv run pytest tests/unit/test_leads_basic.py tests/data/test_lead_order.py -q`
Out of scope: labels, splits, full cache, models.
Kickoff prompt:
> Milestone M1. Read docs/dev/PROGRESS.md, docs/SPEC.md §2.1-2.2 and §3 (only LEADS, LIMB, INDEPENDENT, derive_limb,
> limb_residual_uv). Plan a download script for PTB-XL 1.0.3 (CSVs + records100 only) and PTB-XL+ 1.0.1 (features +
> ECGDeli fiducials) into data/raw/ with SHA256 verification, a `scripts/data_checks.py` that writes every key of SPEC
> §2.2 to results/checks/data_checks.json, the minimal leads.py with float64 tests, and a data test that reorders by
> sig_name and checks III ≈ II - I on 100 records. Never assume lead order or sex coding: measure them. Wait for my
> approval. Out of scope: labels and the cache. Done = the M1 verification command runs; paste its output and the JSON.

---
## M2 — Labels, splits, cache, normaliser, segments, probe sets (Day 2, Tier 0)
Goal: everything downstream reads one cache and one fixed set of ids.
Files: src/ecgxai/data/{labels,splits,cache,normalization,dataset,quality,segments}.py, scripts/make_cache.py,
scripts/make_probes.py, scripts/check_outputs.py (area `data`; later milestones add areas), tests/data/{test_labels,
test_splits,test_segments,test_probes}.py, tests/unit/test_normalizer.py.
Outputs: data/processed/{ptbxl100_mv.npy, meta.parquet, segments.npz}, results/probe_ids.json, results/checks/segments.png.
Interfaces: SPEC §2.3, §2.4, §2.5.
Acceptance: superclass counts before dropping equal NORM 9514, MI 5469, STTC 5235, CD 4898, HYP 2649 (or the
difference is explained in docs/decisions.md); dropped count logged; splits patient-disjoint; normaliser fitted on
train ids only (hash stored); segments partition every sample into the 6 waves; fallback rate reported; 20 random
records plotted with shaded waves; probe_ids.json written once, sha256 recorded in docs/dev/PROGRESS.md.
Verification: `make cache && uv run pytest tests/data tests/unit/test_normalizer.py -q && uv run python scripts/check_outputs.py --area data`
Out of scope: models, augmentation, perturbations.
Kickoff prompt:
> Milestone M2. Read docs/dev/PROGRESS.md, docs/SPEC.md §2.3-2.6 and .claude/rules/data-leakage.md. Propose a plan for labels,
> splits (val_a / val_b by patient_id, seed 0), the memory-mapped cache, the per-lead normaliser (fit on train ids only),
> quality flags, wave segments from ECGDeli fiducials (rate as recorded in docs/decisions.md) with the fallback windows
> of SPEC §2.3, the probe sets of SPEC §2.4, and scripts/check_outputs.py with an area `data`. Write the tests first and
> show them failing, then implement. results/probe_ids.json is written once and becomes read-only. Out of scope: models.
> Done = paste the M2 verification output and the probe_ids sha256.

---
## M3 — Lead groups, physically consistent perturbations, electrode noise, artefact injector (Day 2, Tier 0)
Goal: one tested place for every operation that touches leads, so later code cannot create impossible ECGs.
Files: src/ecgxai/leads.py (complete), src/ecgxai/perturb.py, src/ecgxai/data/{electrode_noise,artifact}.py,
tests/unit/{test_leads,test_perturb,test_electrode_noise,test_artifact}.py.
Interfaces: SPEC §2.3 (electrode_noise, artifact), §3.
Acceptance: `from_independent(to_independent(x))` reproduces x when identities hold; `propagate_delta` leaves unmasked
samples bit-identical; every `replace_u` / `replace_groups` strategy preserves `limb_residual_uv` (float32 tol);
`independent_grad` equals autograd of f(from_independent(u)) on a random linear model (float64, 1e-10);
`aggregate_groups` contribution sums equal total sums; electrode noise output satisfies the limb identities;
`assign_artifact` hits the target rates within 2 % on 10 000 draws; spike appears in the expected leads with the
expected signs (II, III, aVF positive; aVR, aVL negative halves; V1-V6 minus one third).
Verification: `uv run pytest tests/unit/test_leads.py tests/unit/test_perturb.py tests/unit/test_electrode_noise.py tests/unit/test_artifact.py -q`
Out of scope: models, explainers.
Kickoff prompt:
> Milestone M3. Read docs/SPEC.md §2.3 (electrode_noise, artifact) and §3 and .claude/rules/xai-implementation.md.
> Plan property tests first (float64 where stated) for every acceptance item of M3, then implement leads.py, perturb.py,
> electrode_noise.py and artifact.py so they pass. The donor bank for `infill` uses NORM-only train records and the
> segments from M2. Wait for approval. Out of scope: models and explainers. Done = paste the pytest output.

---
## M4 — Models and wrappers (Day 2, Tier 0)
Goal: two re-implemented architectures that work with captum and zennit.
Files: src/ecgxai/models/{layers,xresnet1d,resnet1d_wang,wrappers}.py, tests/unit/test_models.py.
Interfaces: SPEC §4.
Acceptance: forward shapes for T in {250, 1000} and in_leads in {12, 1, 2, 3, 6, 8}; parameter counts printed and
recorded in docs/dev/PROGRESS.md; no inplace ReLU and no reused ReLU module; `ResidualSum` used for all residual additions;
`blocks_for_randomisation` returns the six named blocks; captum Saliency and LayerGradCam run; zennit EpsilonPlusFlat
with SequentialMergeBatchNorm runs and relevance sum is within 5 % of the logit on random input (biases excluded);
NormalizedModel output equals model(normalise(x)); IndependentInputWrapper reproduces the logits of the original x
exactly when u = to_independent(x).
Verification: `uv run pytest tests/unit/test_models.py -q`
Out of scope: training. No code from GPL repositories; cite the papers in docstrings.
Kickoff prompt:
> Milestone M4. Read docs/SPEC.md §4 and the licensing section of CLAUDE.md. Plan xresnet1d50 and resnet1d_wang written
> from the architecture description in SPEC §4 (do not open or copy helme/ecg_ptbxl_benchmarking), the wrappers, and
> tests for every M4 acceptance item. Tests first. Wait for approval. Done = paste the pytest output and the parameter counts.

---
## M5 — Training loop, metrics, pilot run (Day 3 morning, Tier 0, gate G2)
Goal: reproducible training with every config option, model metrics with CIs, and a CPU pilot that fixes the grid cost.
Files: src/ecgxai/config.py, src/ecgxai/train/{loop,optim,transforms}.py, src/ecgxai/eval/{metrics,bootstrap,delong,calibration}.py,
scripts/train.py, scripts/check_runs.py, configs/train/{pilot,resnet1d_wang_superdiag,xresnet1d50_superdiag}.yaml, tests/unit/test_metrics.py,
tests/unit/test_leakage_guards.py (`test_no_augment_eval`, `test_no_fold10_metrics_outside_final_eval`, grep-based),
tests/integration/test_train_smoke.py.
Interfaces: SPEC §5, §6, §7 (metrics part).
Acceptance: `uv run python -m ecgxai.config validate <cfg>` works (used by the run-experiment skill); every option of the config schema (leads subset, augment, sample_weights, shuffle_labels, remove_segment,
artifact, bandpass, early_stopping) implemented and covered by a 1-batch `--dry-run` test; metrics tested against
sklearn and a hand case for bootstrap and DeLong; 1-epoch smoke run on 200 records on CPU in < 3 min; pilot on the
laptop CPU (resnet1d_wang, R1 config, 10 epochs, seed 0) reaches val_a macro AUROC >= 0.90 (P1.1); windowed-vs-10 s
comparison (P1.3) recorded. Grid cost (gate G2), recorded in docs/decisions.md:
- measure seconds per epoch on the full train set for each model (resnet1d_wang from the pilot; xresnet1d50 from one
  timed epoch), and for subdiag and lead-subset inputs if they differ by > 10 %;
- estimate = sum over queued runs of (expected epochs x seconds per epoch), expected epochs = 30 (the maximum) for
  early-stopped runs and 15 for R4 until R1 s0 finishes; report it per grid ID and in total (CPU hours);
- cut rule, fixed now (before any grid result): budget B = 48 CPU hours for the whole grid. If the estimate exceeds B,
  drop items in this order until it fits, and record each cut in docs/decisions.md:
  1. level 2: R8 and R10; 2. R2 s1-2; 3. R3 s1-2; 4. R9 rho 0.5 and R9 seed 1; 5. R6 and R7 down to 1 seed (s0);
  6. R5 random subsets down to 1 per k (the first seeded subset; P8.1 then reports the random spread as not
  available); 7. R3 s0 with xresnet1d50 widen=0.5 (SPEC §4).
  Never cut: R1 s0-4 (P1.2, P5.2), R2 s0 (P6), R3 s0 (P5.3), R4 (P1.4, P2.2), R9 rho 0 and 0.9 s0 (P7), R5 XAI and
  clinical subsets (P8.1), R5 k=8 (P8.2). If the estimate still exceeds B after step 7, stop and ask the human.
- re-application: when R1 s0 finishes, recompute the estimate with its measured epoch count (and later with the mean
  of finished runs whenever it differs by > 25 %) and re-apply the same rule in the same order; log the result.
Verification: `uv run pytest tests/unit/test_metrics.py tests/unit/test_leakage_guards.py tests/integration/test_train_smoke.py -q && make train CFG=configs/train/pilot.yaml SEED=0 && uv run python scripts/check_runs.py --pattern pilot`
Out of scope: the grid, glass-box models, XAI. Use the `run-experiment` skill for the CPU launch (tmux).
Kickoff prompt:
> Milestone M5. Read docs/dev/PROGRESS.md, docs/SPEC.md §5-7 and .claude/rules/{data-leakage,eval-statistics}.md. Plan the
> config dataclasses (every option in SPEC §5, each with a dry-run test), the training loop with determinism flags,
> metrics (macro AUROC, AUPRC, Fmax, F1 at val_a thresholds, ECE, Brier, patient bootstrap, paired bootstrap, DeLong,
> temperature), scripts/train.py with --dry-run and early stopping, scripts/check_runs.py, and the pilot config.
> Tests first. After the pilot finishes, record the gate G2 numbers: seconds per epoch per model, the grid cost
> estimate against the 48 CPU-hour budget and the cuts the M5 rule implies. Out of scope: the full grid. Done = paste
> the M5 verification output and the G2 numbers.

---
## M6 — Training grid and baselines (Day 3, Tier 0)
Goal: main checkpoints training on the laptop CPU queue; glass-box and trivial baselines on val_a.
Files: scripts/make_grid_configs.py, scripts/launch_grid.sh, configs/train/* (R1-R4, R9 rho 0 / 0.9, R5 clinical and
random subsets; after the M5 cuts), src/ecgxai/glassbox/{features,models}.py, scripts/run_glassbox.py, tests/unit/test_glassbox.py,
results/main_run.txt (written when R1 s0 finishes).
Interfaces: SPEC §5 (grid), §7 (baselines).
Acceptance: day-3 CPU queue launched (see top of this file) and listed in docs/dev/PROGRESS.md; R1 s0-2, R2 s0,
R3 s0 and R4 finished with history, val predictions and metrics (checked the next morning); LR (age+sex), LR
(features) and EBM fitted on train with hyperparameters chosen on val_a; results/glassbox/val_a_metrics.csv with
macro AUROC and CI for prevalence, LR, EBM and the CNN; `test_glassbox_fit_train_only` passes.
Verification: `uv run python scripts/check_runs.py --expect R1:0-2,R2:0,R3:0,R4:0 && make glassbox && cat results/glassbox/val_a_metrics.csv`
Out of scope: fold-10 numbers; XAI.
Kickoff prompt:
> Milestone M6. Read docs/dev/PROGRESS.md (gate G2, grid cost and cuts), docs/SPEC.md §5 and §7 and the run-experiment skill.
> Plan: scripts/make_grid_configs.py for R1-R10 (skipping runs cut at M5), the sequential CPU queue script, launching
> the day-3 queue from the top of docs/MILESTONES.md, then the glass-box pipeline (Uni-G features + age + sex; imputer
> and scaler fitted on train ids only) while the queue runs (leave CPU cores for it). Run the leakage-auditor subagent on the glass-box code. Wait for approval. Done = paste the
> M6 verification output (tomorrow morning for the run checks).

---
## M7 — Local explainers (course) and controls (Day 4, Tier 0)
Goal: cached local explanations for the main models on the validation probes.
Files: src/ecgxai/xai/{base,registry,gradients,ig_baselines,smoothgrad,occlusion,gradcam,controls,store}.py,
scripts/run_xai.py, tests/unit/test_xai_local.py, scripts/check_outputs.py (area `xai`),
src/ecgxai/viz/{style,figures}.py and scripts/make_figures.py (registry of figure functions; later milestones add theirs
with the make-report-figure skill).
Interfaces: SPEC §8.1, §8.2 (course rows and controls), §8.4.
Acceptance: every registry method returns an Explanation with finite native and group_time maps of the right shapes;
IG completeness P3.6 on probe_val; all IG baselines satisfy the limb identities; SmoothGrad noise and occlusion
perturbations pass `limb_residual_uv` checks; `run_xai.py` refuses probe_test unless the run_id is in
results/frozen_models.yaml; attributions cached for R1 s0-2 (course + controls) and R2 s0 (on probe_val_sub);
the `xai-sanity-battery` skill run on saliency and ig_zero (steps that need M9 are skipped and noted);
figures F1 and F2 (dev inputs) produced by `uv run python scripts/make_figures.py --fig F1` / `--fig F2`.
Verification: `uv run pytest tests/unit/test_xai_local.py -q && make xai METHODS=course,controls SPLIT=probe_val && uv run python scripts/check_outputs.py --area xai`
Out of scope: TIMING, LRP, Shapley, counterfactuals, prototypes (M11); evaluation metrics (M9).
Kickoff prompt:
> Milestone M7. Read docs/dev/PROGRESS.md, docs/SPEC.md §8.1, §8.2 and §8.4 and .claude/rules/xai-implementation.md. Plan the
> Explanation dataclass, registry, the course explainers and controls with the exact parameters of SPEC §8.2, the
> attribution store and scripts/run_xai.py (batching over records, one target per pair). Tests first on a tiny model.
> Wait for approval. Out of scope: frontier methods and metrics. Done = paste the M7 verification output and the
> sanity-battery table.

---
## M8 — Global explanations and lead ranking (Day 4, Tier 0)
Goal: class-wise global profiles, grouped permutation importance, sensitivity profiles, glass-box comparison and the
independent-lead ranking used by lead reduction.
Files: src/ecgxai/xai/{global_,sensitivity}.py, src/ecgxai/glassbox/regions.py, scripts/run_global.py,
tests/unit/test_global.py, scripts/check_outputs.py (area `global`).
Outputs: results/global/<run_id>/{cohort_profile.npz, pfi.csv, wave_ablation.csv, group_wave_ablation.csv,
sensitivity_profile.csv}, results/glassbox/region_importance.csv, results/global/lead_ranking.json.
Interfaces: SPEC §7 (regions), §8.3, §11.1 (ranking).
Acceptance: cohort profiles (N, 7, 6) for every course method on R1 s0-2 (correctly predicted probe_val positives) with
bootstrap CIs; grouped PFI at group and independent-lead level on rank_val (10 repeats); wave ablation with interp and
mean; sensitivity profiles with mean, quantiles and max; glass-box vs CNN agreement per class; lead_ranking.json from the
default IG baseline (chosen on probe_val as recorded in docs/decisions.md); unmapped glass-box features listed;
figure F3 (dev).
Verification: `uv run pytest tests/unit/test_global.py -q && make global && uv run python scripts/check_outputs.py --area global`
Out of scope: fold-10 global numbers (final_eval.py only).
Kickoff prompt:
> Milestone M8. Read docs/dev/PROGRESS.md, docs/SPEC.md §7 (regions), §8.3 and §11.1. Plan the global functions, the
> feature-to-region map for PTB-XL+ Uni-G features, scripts/run_global.py and the lead ranking. All perturbations go
> through ecgxai.perturb. Tests first. Development data only (rank_val, probe_val). After this milestone, generate and
> launch the R5 XAI-subset configs with the run-experiment skill. Done = paste the M8 verification output and the ranking.

---
## M9 — XAI evaluation battery, core (Day 5, Tier 0, gate G3)
Goal: the critical evaluation that answers RQ2 and RQ3 on validation data, with criteria fixed before running.
Files: configs/prereg.yaml, configs/clinical_masks.yaml (verbatim copies; commit them first), src/ecgxai/xai_eval/
{randomization,faithfulness,agreement,stability,localization,complexity,amplitude}.py, scripts/run_xai_eval.py,
scripts/make_tables.py and src/ecgxai/viz/tables.py (T1, T2), tests/unit/{test_xai_eval,test_prereg}.py, scripts/check_outputs.py (area `xai_eval`).
Interfaces: SPEC §9; docs/PREREGISTRATION.md P2, P3.1-P3.4, P3.6, P5, P6; docs/CLINICAL_MASKS.md.
Acceptance: prereg.yaml and clinical_masks.yaml committed before any battery run (hash in docs/dev/PROGRESS.md) and
`test_prereg_matches_doc` passes; cascading MPRT, label randomisation (R4) and random logit for all course methods
and controls; deletion and insertion with zero, mean and interp plus random floor; agreement at time, group_segment and
group; seed stability R1 s0-2 (s3-4 added when available) and R1 vs R3; localisation on R2 s0 with bootstrap CIs and
worst case; complexity; amplitude tracking; T2 scorecard (dev) with pass / fail / inconclusive per P9;
figures F4-F7 and table T1 (dev); `run_xai_eval.py` supports `--methods`, `--only` and `--n` (used by the
xai-sanity-battery skill).
Verification: `uv run pytest tests/unit/test_xai_eval.py tests/unit/test_prereg.py -q && make xai-eval SPLIT=probe_val SUITE=core && make tables && uv run python scripts/check_outputs.py --area xai_eval`
Out of scope: infill strategy, comprehensiveness / sufficiency, robustness, reliance (M12); fold 10.
Kickoff prompt:
> Milestone M9. Read docs/dev/PROGRESS.md, docs/SPEC.md §9, docs/PREREGISTRATION.md and docs/CLINICAL_MASKS.md, and
> .claude/rules/{xai-implementation,eval-statistics}.md. The first step of your plan must be: create configs/prereg.yaml
> and configs/clinical_masks.yaml as verbatim machine copies, add test_prereg_matches_doc, and commit, before any
> battery code runs (both files are frozen by a hook once created, so get them right). Then plan the core
> battery and scripts/run_xai_eval.py (reads the attribution store; per-sample metrics; aggregation with bootstrap) and
> the dev scorecard. Report every criterion exactly as defined; do not tune thresholds. Wait for approval. Done = paste
> the M9 verification output and the scorecard.

---
## M10 — Actionable use, Tier 0: lead reduction (KAR), fairness audit, calibration and conformal (Day 6, Tier 0, gate G4)
Goal: before/after tables that need no retraining, so every rubric item is covered on validation data.
Files: src/ecgxai/interventions/{lead_reduction,fairness,calibration_conformal}.py, scripts/run_intervention.py,
tests/unit/test_interventions.py, scripts/check_outputs.py (area `interventions_t0`).
Interfaces: SPEC §11.1 (KAR), §11.2 (audit + ThresholdOptimizer), §11.4; PREREGISTRATION P8.
Acceptance: KAR table for k in {1, 2, 3, 6, 8} with XAI, clinical and random subsets and paired bootstrap; fairness
MetricFrame by sex and age bin, ThresholdOptimizer per class fitted on val_a with before/after TPR gaps (AUROC unchanged
by construction, stated in the table note); temperature scaling and CRC (calibrated on val_b, dev recall reported on
val_a) with the 10 largest sets explained; `test_val_b_usage` passes; leakage-auditor verdict CLEAN; Tier 1 part of
the CPU queue launched; figures F10 (KAR), F11 (fairness part), F12 and tables T3, T4, T6 (dev). Gate G4: docs/dev/PROGRESS.md shows every rubric row of the plan with a validation artefact.
Verification: `make intervention NAME=lead_reduction_kar && make intervention NAME=fairness && make intervention NAME=conformal && uv run python scripts/check_outputs.py --area interventions_t0`
Out of scope: retraining-based arms (M13), fold 10.
Kickoff prompt:
> Milestone M10. Read docs/dev/PROGRESS.md, docs/SPEC.md §11.1, §11.2, §11.4 and docs/PREREGISTRATION.md P8. Plan the KAR lead
> reduction (removed independent leads replaced with replace_u "mean"), the fairness audit with MetricFrame and a
> prefit ThresholdOptimizer per class on val_a, and calibration + MAPIE CRC on val_b (verify the controller signature
> against the installed version first and record it in docs/decisions.md). Tables use exactly the columns of SPEC §11.
> Run the leakage-auditor subagent before committing. Then launch the Tier 1 queue. Done = paste the M10 verification
> output, the three tables and the G4 checklist.

---
## M11 — Frontier and example-based explainers (Day 7, Tier 1)
Goal: TIMING, LRP, group x wave Shapley, Native-Guide-style counterfactuals and prototypes, cached for evaluation.
Files: src/ecgxai/xai/{timing,lrp,shapley,examples}.py, scripts/run_xai.py (add `--examples`), tests/unit/test_xai_frontier.py, scripts/check_outputs.py
(area `xai_frontier`), docs/THIRD_PARTY.md (TIMING row). Optional Tier 3: envs/tint/{pyproject.toml,run_masks.py}.
Interfaces: SPEC §8.2 (timing, lrp_epsplus, shapley_gs, example-based).
Acceptance: TIMING masks shared across leads and coverage counts stored; LRP conservation check per sample stored (and
LRP marked "failed" rather than patched if it does not hold within half a day); Shapley with two sampling seeds and the
Monte Carlo spread reported; counterfactual validity, fraction of time replaced, L2 and plausibility on up to 30 cases;
k-NN neighbour-label agreement; all frontier methods added to the M9 core battery output (rerun core suite for them).
Verification: `uv run pytest tests/unit/test_xai_frontier.py -q && make xai METHODS=frontier,shapley_gs SPLIT=probe_val && make examples SPLIT=probe_val && make xai-eval SPLIT=probe_val SUITE=core && uv run python scripts/check_outputs.py --area xai_frontier`
Out of scope: Dynamask / ExtremalMask unless Tier 3 time exists; CDIG.
Kickoff prompt:
> Milestone M11. Read docs/dev/PROGRESS.md, docs/SPEC.md §8.2 and docs/THIRD_PARTY.md. Check the TIMING repository license
> first and record it; implement TIMING from the paper equation (masks shared across all 12 leads). Plan LRP with zennit
> (verify the 1.0.0 API on a toy net before the real model), Shapley over 42 group x wave players with replace_groups,
> and the example-based methods. Tests first. Wait for approval. Done = paste the M11 verification output.

---
## M12 — Extended battery and salience-vs-reliance control (Day 7, Tier 1)
Goal: robustness, the fourth replacement strategy, comprehensiveness / sufficiency and the injected-artefact control.
Files: src/ecgxai/xai_eval/{robustness,reliance}.py, src/ecgxai/xai_eval/faithfulness.py (infill, comprehensiveness,
sufficiency), scripts/run_xai_eval.py (suites `extended` and `reliance`), src/ecgxai/interventions/roar_segments.py (Tier 2), tests/unit/test_xai_eval_ext.py,
scripts/check_outputs.py (area `xai_eval_ext`).
Interfaces: SPEC §9 (robustness, infill, comp/suff, Tier 2 independent-layer randomisation and mask shift), §10, §11.5;
PREREGISTRATION P3.5, P3.7, P4, P7.
Acceptance: LLE and avg sensitivity with electrode-level noise and prediction filter; infill deletion with donors;
comprehensiveness / sufficiency at 5, 10, 20 %; reliance table for rho in {0, 0.9} (and 0.5 if R9 finished) with
P7.1 validity reported first; ROAR segment table if R10 finished; scorecard T2 regenerated; figures F8, F9 (dev).
Verification: `uv run pytest tests/unit/test_xai_eval_ext.py -q && make xai-eval SPLIT=probe_val SUITE=extended && make reliance SPLIT=probe_val && make tables && uv run python scripts/check_outputs.py --area xai_eval_ext`
Out of scope: changing any threshold; retraining.
Kickoff prompt:
> Milestone M12. Read docs/dev/PROGRESS.md, docs/SPEC.md §9-§10 and §11.5 and docs/PREREGISTRATION.md P3-P4 and P7. Plan the
> robustness metrics with gaussian_electrode_noise, the infill strategy, comprehensiveness / sufficiency, and
> reliance.py (same records with and without the artefact; intervention is the ground truth). Report P7.1 before
> interpreting P7.2-P7.3. Tests first. Wait for approval. Done = paste the M12 verification output and the reliance table.

---
## M13 — Actionable use, Tier 1: ROAR lead reduction, noise and pacemaker audit, reweighting, subgroup explanations (Day 8 morning, Tier 1)
Goal: complete before/after tables for the retraining-based arms.
Files: src/ecgxai/interventions/{noise_audit,subgroup_explanations}.py, updates to lead_reduction.py (ROAR) and
fairness.py (reweighting arm), tests/unit/test_interventions_t1.py, scripts/check_outputs.py (area `interventions_t1`).
Interfaces: SPEC §11.1 (ROAR), §11.2 (reweighting, explanation differences), §11.3; PREREGISTRATION P8.
Acceptance: ROAR table with all finished R5 runs (missing runs listed); noise audit for clean / noisy / drift / static /
burst / paced subsets before and after R7 (and R8 if finished) plus the flag-and-defer coverage curve; reweighting arm
in the fairness table; female vs male cohort-profile differences for HYP and MI with bootstrap CIs; sex probe AUROC; F10, F11 and T3-T5
updated (dev).
Verification: `make intervention NAME=lead_reduction_roar && make intervention NAME=noise && make intervention NAME=reweight && make intervention NAME=subgroup_explanations && uv run python scripts/check_outputs.py --area interventions_t1`
Out of scope: fold 10; new training runs (whatever is not finished by the G5 freeze is dropped).
Kickoff prompt:
> Milestone M13. Read docs/dev/PROGRESS.md (finished runs), docs/SPEC.md §11 and docs/PREREGISTRATION.md P8. Plan the ROAR
> analysis over the finished R5 runs, the noise and pacemaker audit with R7/R8, the reweighting arm (R6) and the
> subgroup explanation differences. Use only val_a. Run the leakage-auditor subagent before committing. Wait for
> approval. Done = paste the M13 verification output and the tables.

---
## M14 — Freeze and final evaluation (Day 8 afternoon, Tier 0, gate G5)
Goal: the test fold is used once, for every reported number.
Files: results/frozen_models.yaml, scripts/final_eval.py, `--frozen` mode in scripts/run_xai.py and scripts/run_xai_eval.py
(iterate over the run_ids in frozen_models.yaml; suite `all`), tests/integration/test_frozen_eval_logic.py (tests the
functions of final_eval on synthetic data; the file name must not contain "final_eval" because the bash hook blocks
commands mentioning that script), scripts/check_outputs.py (area `final`).
Human steps: review results/frozen_models.yaml; then create `results/FINAL_EVAL_UNLOCKED` yourself (touch it in a
terminal outside Claude Code).
Acceptance: XAI, battery and reliance computed on probe_test / probe_test_sub only for frozen run_ids; one
`make final-eval` run writes results/final/*.csv and MANIFEST.json; figures and tables regenerated from results only;
docs/dev/PROGRESS.md lists the final numbers next to the dev numbers without editing either.
Verification: `make xai-final && make final-eval && make figures && make tables && uv run python scripts/check_outputs.py --area final`
Out of scope: any change to models, thresholds or criteria after the unlock.
Kickoff prompt:
> Milestone M14. Read docs/dev/PROGRESS.md, docs/SPEC.md §12 and CLAUDE.md data-split rules. Step 1: write
> results/frozen_models.yaml listing every run_id the report uses and stop so I can review it. Step 2 (after my OK):
> implement scripts/final_eval.py as the only entry point for fold-10 label metrics and test its functions in
> tests/integration/test_frozen_eval_logic.py on synthetic data; run `make xai-final` (probe_test sets, frozen runs
> only). Step 3: tell me to create results/FINAL_EVAL_UNLOCKED; after I confirm, run `make final-eval` once, then
> figures and tables. Never rerun final-eval to change a result. Done = paste the verification output and MANIFEST.json.

---
## M15 — Report, cards and domain insights (Day 9, Tier 0)
Goal: the 8-page report (5-6 recommended) and supporting documents, every number traceable.
Files: report/main.tex (or report/main.md if no TeX; decision in docs/decisions.md), report/captions/*.md,
docs/model_card.md, docs/data_card.md, docs/domain_insights.md (one page for a cardiologist), scripts/check_report_numbers.py.
Acceptance: sections Introduction, Data and Methods, Results, Actions and Insights, Discussion; <= 8 pages; every number
found in results/final/*.csv; limitations, ethics, stakeholder misinterpretation risks and regulation present; every
explanation claim was checked with the `xai-critic` subagent and its verdict is recorded in docs/dev/PROGRESS.md.
Verification: `make report && uv run python scripts/check_report_numbers.py && pdfinfo report/main.pdf | grep Pages`
Out of scope: new analyses.
Kickoff prompt:
> Milestone M15. Read docs/dev/PROGRESS.md, docs/FIGURES.md, docs/PREREGISTRATION.md and results/final/. Plan the report
> skeleton with the page budget in docs/FIGURES.md (report outline), the model and data cards, the domain-insights sheet, and
> scripts/check_report_numbers.py. For each claim about what the model uses, run the xai-critic subagent first and
> keep only supported or explicitly weakened claims. Wait for approval. Done = paste the verification output.

---
## M16 — Demo: static gallery (primary) and Gradio app (Day 9, Tier 1 / 2)
Goal: a public, zero-cost demo that survives grading.
Files: scripts/build_gallery.py, demo/site/ (generated), .github/workflows/pages.yml, demo/gradio_app.py (Tier 2),
demo/next/ (Tier 3, optional), scripts/check_outputs.py (area `demo`).
Acceptance: the gallery builds from results only, opens locally, shows about 20 curated probe_test cases (correct,
wrong, noisy, paced, uncertain) with 12-lead plots, group-level maps for 3 methods, neighbours, counterfactual,
conformal set and a "how to read / how not to read" panel; Pages workflow deploys demo/site; Gradio runs on CPU
locally if Tier 2 is reached (decision rule: only if the gallery is done by 18:00).
Verification: `make gallery && uv run python scripts/check_outputs.py --area demo`
Out of scope: hosting a model server.
Kickoff prompt:
> Milestone M16. Read docs/FIGURES.md (G1) and .claude/rules/figures.md. Plan build_gallery.py producing a static site
> in demo/site/ from results/ only, the Pages workflow, and (only if time) a local Gradio app that loads a frozen
> checkpoint on CPU. Wait for approval. Done = paste the M16 verification output and a screenshot path.

---
## M17 — Release and clean-clone reproduction (Day 10, Tier 0)
Goal: anyone can reproduce every figure and table on CPU from a fresh clone.
Files: scripts/release_checkpoints.py, Makefile target fetch-checkpoints, README.md (final), CITATION.cff, LICENSE.
Acceptance: frozen checkpoints published (GitHub release or HF Hub) with the model card; a fresh clone in a temporary directory runs
SPEC §13 end to end; README has the problem, stakeholders, results table, main figure, demo link and commands; final
rubric review recorded in docs/dev/PROGRESS.md.
Verification: `D=$(mktemp -d) && git clone . $D/repro && cd $D/repro && uv sync --frozen && make fetch-checkpoints && make data && make cache && make test-all && make figures && make tables && make gallery && uv run python scripts/check_outputs.py --area all`
Out of scope: new results.
Kickoff prompt:
> Milestone M17. Read docs/dev/PROGRESS.md and docs/SPEC.md §13. Plan the checkpoint release, the fetch target and the
> clean-clone reproduction in a fresh temporary directory (never `rm -rf` near data/: the bash hook blocks it). Fix only reproduction bugs; do not change results. Wait for approval.
> Done = paste the full clean-clone verification output.
