---
paths:
  - "src/ecgxai/data/**/*.py"
  - "src/ecgxai/train/**/*.py"
  - "src/ecgxai/glassbox/**/*.py"
  - "src/ecgxai/interventions/**/*.py"
  - "scripts/**/*.py"
  - "configs/**/*.yaml"
---
# Data leakage rules
- Splits come only from `ecgxai.data.splits.make_splits`; never re-split or shuffle across folds.
- Anything fitted (normaliser, imputer, scaler, glass-box model, temperature, thresholds, ThresholdOptimizer, lead ranking,
  IG baseline choice, XAI hyperparameters) is fitted on `train` or `val_a` only, and the function takes the ids explicitly.
- `val_b` is read only by `interventions/calibration_conformal.py`.
- Fold 10 (`test`) labels are read only by `scripts/final_eval.py`. XAI scripts may read `probe_test*` records only for run_ids
  in `results/frozen_models.yaml`. Any other access is a bug.
- Probe sets are read from `results/probe_ids.json`; never regenerate or filter them by model output.
- Augmentation (electrode noise, artefact assignment, sample weights) applies only to the training Dataset; evaluation
  Datasets use `augment=None`. The artefact assignment for R9 applies to train and val_a, never to test labels.
- Every new fitting function gets a test asserting which ids it saw.
