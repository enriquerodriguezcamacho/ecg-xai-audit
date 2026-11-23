# Can a cardiologist trust these explanations? An end-to-end XAI audit of a 12-lead ECG classifier

> Research and teaching project for the course "Ethics and Explainability of AI". Not a medical device; not for
> clinical use.

## Problem
Deep 12-lead ECG classifiers reach high AUROC on public benchmarks, and their heatmaps look convincing. A cardiology
service that receives such a heatmap, and a manufacturer that puts it in its technical documentation, need to know
whether it reflects what the model actually uses. This repository audits the explanations of a 1D ResNet trained on
PTB-XL (multi-label superdiagnostic task, plus a subclass model for clinical localisation) end to end: what the model
uses, whether explanations are faithful, stable and robust, whether they confuse salience with reliance, and whether
acting on them improves the model.

## Stakeholders
- Cardiology service: reads explanations next to the prediction; needs to know when not to trust them.
- Regulatory team of a manufacturer: needs evidence for transparency, human oversight, accuracy and robustness
  (EU MDR; AI Act high-risk systems via Annex I).

## What is inside
- Models: resnet1d_wang (main model) and xresnet1d50 (second architecture), both re-implemented in plain PyTorch;
  pilot and first runs on a laptop CPU, the rest of the grid on Kaggle GPUs (docs/decisions.md D-020); logistic regression and EBM on PTB-XL+
  features; trivial baselines.
- Explanations: Saliency, Input x Gradient, Integrated Gradients (baseline study), SmoothGrad, occlusion, Grad-CAM-1D,
  lead-group x wave Shapley sampling, counterfactuals, prototypes; TIMING and LRP; global profiles and grouped
  permutation importance.
- Evaluation: randomisation checks, deletion/insertion under four replacement strategies, retraining after removal,
  robustness to electrode-level noise, seed and method agreement, localisation against clinical lead x wave masks,
  and an injected-artefact control that separates salience from reliance. Criteria were pre-registered
  (docs/PREREGISTRATION.md).
- Actions: explanation-guided lead reduction for wearables, sex/age fairness audit and mitigation, noise and
  pacemaker audit, calibration and conformal risk control.

## Results
| | Value (95 % CI) |
|---|---|
| Main model macro AUROC (test, fold 10) | TBD |
| Best glass-box macro AUROC (test) | TBD |
| Methods passing the trust scorecard | TBD |
| Lead reduction: 3 XAI-chosen leads, % of 12-lead AUROC | TBD |

Figures: report/figures/. Demo gallery: <GitHub Pages link>.

## How to run
```bash
uv sync --frozen                 # Python 3.12
make data && make cache          # PTB-XL 1.0.3 + PTB-XL+ 1.0.1 (CC BY 4.0), about 1 GB at 100 Hz
make fetch-checkpoints           # or train: make train CFG=configs/train/resnet1d_wang_superdiag.yaml SEED=0 DEVICE=cpu|cuda
make xai && make xai-eval        # explanations and evaluation on validation probes
make figures && make tables && make gallery
```
Full reproduction from a clean clone: docs/SPEC.md §13. GPU training on Kaggle (private datasets, resumable runner,
validated import): scripts/kaggle/ and docs/decisions.md D-020, D-022.

## Data and citations
PTB-XL v1.0.3 (Wagner et al. 2022, PhysioNet, https://doi.org/10.13026/kfzx-aw45; Wagner et al., Scientific Data
2020) and PTB-XL+ v1.0.1 (Strodthoff et al. 2023, PhysioNet, https://doi.org/10.13026/g6h6-7g88; Strodthoff et al.,
Scientific Data 2023), both CC BY 4.0; PhysioNet: Pollard et al., Nature Health 2026. Benchmark reference: Strodthoff et al., IEEE JBHI 2021. Third-party code: docs/THIRD_PARTY.md.

## Repository layout
`src/ecgxai/` library · `scripts/` command-line entry points · `configs/` YAML · `tests/` · `report/` · `demo/` · `docs/`.
