# ecg-xai-audit

End-to-end audit of the explanations of a 12-lead ECG classifier (PTB-XL v1.0.3, 100 Hz, 10 s; multi-label
superdiagnostic model + subclass model for localisation) for the course "Ethics and Explainability of AI".
Central question: can a cardiologist trust these explanations?
Spec: docs/SPEC.md. Milestones: docs/MILESTONES.md. Criteria: docs/PREREGISTRATION.md. Masks: docs/CLINICAL_MASKS.md.
Figures/tables: docs/FIGURES.md. Decisions: docs/decisions.md. Handoff between sessions: docs/dev/PROGRESS.md.

## Start of every session
- Read docs/dev/PROGRESS.md, then the active milestone in docs/MILESTONES.md, then only the SPEC sections it cites.
- One milestone per session. Items listed as out of scope stay out of scope; note ideas in docs/dev/PROGRESS.md instead.

## Commands
- Install: `uv sync --frozen` (Python 3.12). Never `pip install` into the main env.
- Fast tests (< 60 s): `make test` | all tests: `make test-all` | lint: `make lint` | auto-fix: `make fmt`
- Data: `make data` (download + SHA256), `make checks` (day-1 data checks), `make cache` (data/processed/)
- Train one run: `make train CFG=configs/train/<name>.yaml SEED=<int>` | queue a grid: `make grid GRID=R5`
- Glass-box baselines: `make glassbox`
- Explanations: `make xai METHODS=<set or names> SPLIT=probe_val|probe_val_sub` (RUN defaults to results/main_run.txt)
- Example-based: `make examples SPLIT=probe_val` | global: `make global`
- Evaluation: `make xai-eval SPLIT=probe_val SUITE=core|extended` | artefact control: `make reliance SPLIT=probe_val`
- Interventions: `make intervention NAME=lead_reduction_kar|lead_reduction_roar|fairness|reweight|noise|conformal|subgroup_explanations|roar_segments`
- Outputs: `make figures` | `make tables` | `make gallery` | `make report`
- Test fold (M14 only): `make xai-final`, then `make final-eval` after the human creates the unlock flag.

## Layout
- `src/ecgxai/` library (data, models, train, eval, glassbox, xai, xai_eval, interventions, viz); `scripts/` thin CLIs;
  `configs/` YAML; `tests/{unit,data,integration}`; `report/`; `demo/`.
- `src/ecgxai/leads.py` is the single source of truth for lead order, lead groups and derived limb leads;
  `src/ecgxai/perturb.py` for every replacement / occlusion / removal.
- Outputs: `results/<area>/<run_id>/...`; never overwrite an existing run_id. `data/raw/` is read-only.
  `results/final/` is written only by `scripts/final_eval.py`.

## Conventions
- ECG tensors: float32, shape (N, 12, T), units mV, lead order `ecgxai.leads.LEADS`. Never hard-code lead indices.
- Models take mV through `NormalizedModel` (per-lead z-score fitted on train). Explainers receive mV, explain logits
  (never sigmoid probabilities) and return an `Explanation` with a (N, 7, T) `group_time` map.
- III, aVR, aVL, aVF are linear combinations of I and II. Every perturbation edits the 8 independent leads
  (I, II, V1-V6) via `ecgxai.perturb` and propagates the change; never zero, permute or add noise to one limb lead alone.
- Compare and report attributions at lead-group level (`limb, V1..V6`); never present a single limb lead as evidence.
- Noise for augmentation or robustness is generated at electrode level (`ecgxai.data.electrode_noise`).
- `nn.ReLU(inplace=False)`, one module instance per use; residual additions via `ResidualSum`.
- Seeds via `ecgxai.utils.seed_everything(seed)`; deterministic flags on (SPEC §6).
- Configs are YAML validated by dataclasses in `ecgxai.config`; no hidden defaults in scripts.
- Metrics return per-sample or per-class arrays; aggregation (bootstrap CI, distributions) is separate.
- Type hints and numpy-style docstrings with tensor shapes on every public function.

## Data-split rules (details: .claude/rules/data-leakage.md)
- train = folds 1-8; val_a / val_b = fold 9 split by patient_id (seed 0); test = fold 10.
- val_a: selection, thresholds, temperature, XAI hyperparameters, IG baseline, lead ranking, all development tables.
- val_b: conformal calibration only. Probe sets come only from results/probe_ids.json (frozen after M2).
- IMPORTANT: no label-based metric on fold 10 outside `scripts/final_eval.py`; XAI on `probe_test*` only for run_ids
  listed in `results/frozen_models.yaml` (milestone M14).

## Pre-registration
- IMPORTANT: never change a threshold, criterion or mask after seeing results. docs/PREREGISTRATION.md,
  configs/prereg.yaml and configs/clinical_masks.yaml are hook-frozen; report failures as failures and log
  deviations in docs/decisions.md.

## Licensing and external code
- Do NOT copy code from helme/ecg_ptbxl_benchmarking (GPL-3.0). Re-implement from the paper description and cite.
- Any adapted external code: record repo, commit and license in docs/THIRD_PARTY.md in the same commit.
- Never import `tint` (time-interpret) in `src/`; it lives only in `envs/tint/` (Python 3.11).

## Verification
- IMPORTANT: a task is done only when its milestone verification command has been run in this session and the
  output is shown. Never claim success from reading code.
- Run `make lint && make test` before every commit.
- New numerical code (perturbations, IG baselines, metrics, bootstrap): add a property test on a toy model first.
- After implementing a milestone, ask for the `spec-reviewer` subagent on the diff; after data, training, glass-box
  or intervention changes, also `leakage-auditor`. Before writing any claim into the report, use `xai-critic`.

## Git
- One commit per completed milestone step; message `M<k>: <what>`. Never commit data/, results/, checkpoints, .env.
- Milestones end with the human running `/milestone-handoff M<k>` (updates docs/dev/PROGRESS.md and commits).

## Gotchas
- PTB-XL age 300 means >= 90: map to 90.
- `sex` coding, `sig_name` lead order and the ECGDeli fiducial rate are measured in M1 and recorded in
  docs/decisions.md; never assume them.
- 50 Hz mains noise sits exactly at Nyquist for 100 Hz data: do not simulate it.
- captum `LayerGradCam` returns (N, 1, T'); upsample with `LayerAttribution.interpolate` to T.
- zennit `SequentialMergeBatchNorm` needs each Conv1d immediately followed by its BatchNorm1d in module order.
- The bash hook blocks running `final_eval.py` (python / uv run / `make final-eval`) until the human unlocks M14, and
  any command that creates, moves or removes the unlock flag; reading, grepping or mentioning them passes.
- The bash hook blocks `rm -r...` on paths containing `data`; use a fresh temp directory instead of deleting.
- Compute is CPU only (WSL2 laptop, D-007/D-008): main model resnet1d_wang (R1, 5 seeds), second architecture
  xresnet1d50 (R3, 3 seeds); early stopping on every run except R4; level 2 (R8, R10) is optional.
- Long jobs: launch in `tmux` via the run-experiment skill; never block a session waiting for training.
