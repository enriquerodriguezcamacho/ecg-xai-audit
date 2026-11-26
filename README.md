# Can a cardiologist trust these explanations?

An end-to-end audit of the explanations of a 12-lead ECG classifier, built for the course "Ethics and Explainability
of AI". Research and teaching project: not a medical device and not for clinical use.

![Audit pipeline](report/figures/F0_pipeline.png)

## The problem

Deep ECG classifiers score well on PTB-XL, and the heatmaps that come with their predictions look convincing. A
heatmap is a claim about what drove the output, and a cardiologist reading it next to a suggested diagnosis cannot
tell whether it reflects the model or just looks clinically plausible. I trained a 1D ResNet on PTB-XL, explained it
with eight common attribution methods, and tested the explanations against criteria I pre-registered before computing
the first one (docs/PREREGISTRATION.md). The test fold was used once, after everything else was frozen.

## What I found

Numbers marked [DEV] come from the development split and will be replaced by the frozen test-fold numbers [FINAL].

| | Result |
|---|---|
| Main model, macro AUROC | 0.936 over five seeds [DEV]; fold 10 [FINAL] |
| Glass-box EBM on PTB-XL+ features | 0.936 [DEV]: the price of opacity is close to zero |
| Methods passing weight randomisation (MPRT) | none of eight [DEV] |
| Trust labels | no method "trustworthy", one "use with caution" [DEV]; [FINAL] |
| 8 vs 12 leads | equivalent, difference -0.002 [DEV] |
| XAI-ranked lead subsets vs random subsets | no better at any size [DEV] |
| Sex fairness | reweighting fails; a post-hoc threshold optimizer is evaluated on fold 10 [FINAL] |
| Conformal prediction sets | recall 0.924 for a 0.9 target, 1.8 labels per record [DEV] |

The short version: the maps look plausible, but most of them survive heavy weight randomisation, the plausibility
test passes even for a random map on some subclasses, and the explanations did not find better lead subsets than
chance. The pre-registered label-randomisation control turned out to be too weak and a memorising control changed
four verdicts. The full argument, with every caveat, is in report/main.pdf.

## How it was built

- Physically consistent perturbations: every occlusion, deletion and noise edits the eight independent leads and
  regenerates III, aVR, aVL and aVF, and attributions are read per lead group (limb, V1-V6), never per limb lead.
- A planted-artefact control (a spike correlated with one label at three strengths) measures reliance by
  intervention, so the explanations can be checked against ground truth.
- Every decision taken after the pre-registration is logged with what had been seen when it was taken
  (docs/decisions.md).
- Compute: training on Kaggle GPUs, explanations and the frozen evaluation on a DGX GPU with deterministic kernels,
  checked against an independent CPU run.

## Reproduce

```bash
uv sync --frozen                     # Python 3.12
make data && make cache              # PTB-XL 1.0.3 + PTB-XL+ 1.0.1 (CC BY 4.0), SHA256-checked, ~1 GB at 100 Hz
make train CFG=configs/train/resnet1d_wang_superdiag.yaml SEED=0 DEVICE=cuda
make xai && make xai-eval            # explanations and the battery on the development probe set
make tables && make report           # tables and report/main.pdf
```
The DGX workflow for the frozen evaluation is in docs/M14_DGX_RUNBOOK.md; the full specification is docs/SPEC.md.
Model and data cards: docs/model_card.md, docs/data_card.md.

## Data and citations

PTB-XL 1.0.3 (Wagner et al., PhysioNet 2022, https://doi.org/10.13026/kfzx-aw45; Scientific Data 2020) and PTB-XL+
1.0.1 (Strodthoff et al., PhysioNet 2023, https://doi.org/10.13026/g6h6-7g88; Scientific Data 2023), both CC BY 4.0.
Benchmark reference: Strodthoff et al., IEEE JBHI 2021. Third-party code: docs/THIRD_PARTY.md.

## Layout

`src/ecgxai/` library, `scripts/` entry points, `configs/` YAML, `tests/`, `report/`, `docs/`.
