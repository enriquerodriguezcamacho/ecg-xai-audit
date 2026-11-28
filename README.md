# Can a cardiologist trust these explanations?

An end-to-end, pre-registered audit of the explanations of a 12-lead ECG classifier, built for the course "Ethics and
Explainability of AI" (Máster en Inteligencia Artificial, ICAI – Universidad Pontificia Comillas). Research and
teaching project: not a medical device and not for clinical use.

**Report:** [ecg-xai-report.pdf](https://github.com/enriquerodriguezcamacho/ecg-xai-audit/releases/download/v1.0/ecg-xai-report.pdf)
(8 pages, release v1.0; built from report/main.md with `make report`) · **Walkthrough notebook:**
[notebooks/ecg_xai_walkthrough.ipynb](notebooks/ecg_xai_walkthrough.ipynb) · **Gallery:** [docs/gallery.md](docs/gallery.md)
· **Licence:** [MIT](LICENSE) (code); data CC BY 4.0

![Summary of the audit](docs/gallery/summary.png)

## The problem

Deep ECG classifiers score well on PTB-XL, and the heatmaps that come with their predictions look convincing. A
heatmap is a claim about what drove the output, and a cardiologist reading it next to a suggested diagnosis cannot
tell whether it reflects the model or just looks clinically plausible. I trained a 1D ResNet on PTB-XL, explained it
with six attribution methods (eight configurations) and two global methods, and tested the explanations against
criteria I pre-registered before computing the first one (docs/PREREGISTRATION.md). The test fold (fold 10) was
opened once, after everything else was frozen.

## What I found

All numbers are from fold 10 (2 158 records) unless stated; intervals are patient-level bootstrap 95 % CIs.

| | Result |
|---|---|
| Main model, macro AUROC | 0.927 (five seeds; 0.961 on training folds, 0.936 on val_a) |
| Glass-box EBM on PTB-XL+ features | 0.931 (0.924–0.938): comparable, equivalence not tested (paired +0.004, CI −0.0004 to 0.008) |
| Explanations meeting all pre-registered criteria | none of eight; none passes weight randomisation |
| Saliency and SmoothGrad | faithful and stable, but randomisation checks inconclusive: reliability not established, not shown to be absent |
| Planted-artefact control | not valid at its pre-registered bound (the ρ = 0 model reacts 0.13–0.15 logits) |
| Lead ranking from IG | recovers the clinical sets {I, II} and {I, II, V2}; {I, II, V2} ranks 2nd of all 56 three-lead subsets (exploratory) |
| 8 vs 12 leads | −0.005 (CI −0.009 to −0.002), just outside the equivalence margin |
| Sex fairness | AUROC 0.917 women vs 0.936 men; reweighting and a ThresholdOptimizer did not close the gap |
| Calibration and conformal sets | ECE 0.028 → 0.023; recall 0.909 for a 0.9 target, but 0.893 for women vs 0.924 for men |

The short version: with this battery and these sample sizes, no explanation configuration meets the criteria for a
cardiologist to trust it as it is. That is not a verdict that the methods are useless: Saliency and SmoothGrad are
faithful and stable, IG localises above random maps, and the IG lead ranking agrees with clinical practice. What holds
up for use are the calibrated prediction sets (once calibrated within each sex) and an interpretable model with
comparable discrimination whose largest terms (an R′ wave in V1, Q-wave duration in aVF) match clinical criteria.
Nine claims changed between the development and the test probe sets, which is why the criteria were frozen first.

## How it was built

- Algebraically consistent perturbations: every occlusion, deletion and noise edits the eight independent leads in mV
  and propagates the change to III, aVR, aVL and aVF; attributions are read per lead group (limb, V1–V6), never per
  limb lead.
- A planted-artefact control (a spike correlated with one label at three strengths) measures reliance by
  intervention.
- Every decision taken after the pre-registration is logged with what had been seen when it was taken
  (docs/decisions.md); exploratory analyses never replace a pre-registered verdict.
- Compute: training on NVIDIA T4 GPUs (three runs on an NVIDIA H200 MIG 1g.18gb slice); explanations, the battery
  and the frozen evaluation on the H200 slice with deterministic kernels, checked against an independent CPU run.

## Reproduce

```bash
uv sync --frozen                     # Python 3.12
make data && make cache              # PTB-XL 1.0.3 + PTB-XL+ 1.0.1 (CC BY 4.0), SHA256-checked, ~1 GB at 100 Hz
make fetch-checkpoints               # the 42 frozen runs from release v1.0
make tables && make figures && make report
```
The environment is defined by `pyproject.toml` and pinned in `uv.lock`; `uv sync --frozen` is the supported way to
install it. For tools that only read pip files, `requirements.txt` is the same lock exported with
`uv export --format requirements.txt --no-hashes --no-dev --frozen --no-emit-project -o requirements.txt`
(regenerate it after any change to the lock). It pins the CPU builds of PyTorch, so pip needs the PyTorch index:
`pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu`, then `pip install -e .`.

The walkthrough notebook, saved with its outputs, runs on a CPU in a few minutes: data and splits, a frozen
checkpoint, a small evaluation on development data, IG and Saliency on one record, and the final tables and figures.
The runbook of the frozen evaluation is in docs/dev/; the full specification is docs/SPEC.md. Model and data cards:
docs/model_card.md, docs/data_card.md.

## Data and citations

PTB-XL 1.0.3 (Wagner et al., PhysioNet 2022, https://doi.org/10.13026/kfzx-aw45; Scientific Data 2020) and PTB-XL+
1.0.1 (Strodthoff et al., PhysioNet 2023, https://doi.org/10.13026/g6h6-7g88; Scientific Data 2023), both CC BY 4.0.
PhysioNet: Pollard et al., Nature Health 2026. Benchmark reference: Strodthoff et al., IEEE JBHI 2021. Third-party
code: docs/THIRD_PARTY.md.

## How it was developed

I built the project with Claude Code under process guards that live in the repository: CLAUDE.md and .claude/ hold
the project rules, review agents (leakage, specification, an adversarial critic for every claim about the model) and
hooks that freeze the pre-registration, block test-fold evaluation until I unlock it, and run lint and tests. The
decision log records what was decided, by whom and what had been seen at the time (docs/decisions.md); the working
notes are in docs/dev/.

## Licence

Code under the MIT licence (LICENSE); how to cite it: CITATION.cff. The data keep their own CC BY 4.0 licence.

## Layout

`src/ecgxai/` library, `scripts/` entry points, `configs/` YAML, `tests/`, `notebooks/`, `report/`, `docs/`.
