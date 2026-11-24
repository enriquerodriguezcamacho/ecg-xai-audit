<!--
Report skeleton (M15 prep, 2026-11-23). Outline and page budget: docs/FIGURES.md ("Report outline", max 8 pages,
5-6 recommended, English). Format: Markdown + pandoc + LaTeX (xelatex), decided by the human (D-025); so the report is Markdown built with pandoc + xelatex (D-025, scripts/build_report.sh).
Rules while filling it in:
- every number comes from results/final/*.csv (scripts/check_report_numbers.py, M15); development numbers (val_a,
  probe_val) are never reported as results;
- every claim about what the model uses goes through the xai-critic subagent first; its verdict is logged in PROGRESS.md;
- attributions are discussed at lead-group level (limb, V1..V6), never for a single limb lead;
- failed pre-registered criteria are reported as failed (docs/PREREGISTRATION.md); deviations are listed (§2.6).
[TBD-XAI] = needs the M9-M12 explanation results; [TBD-FINAL] = a fold-10 number from results/final (M14);
[CRITIC] = a claim that must pass the xai-critic subagent before it is written. Cards: docs/model_card.md, docs/data_card.md.
-->

# Introduction

Deep 12-lead ECG classifiers reach high AUROC on public benchmarks, and their heatmaps look convincing. A cardiology
service that receives such a heatmap, and a manufacturer that cites it in its technical documentation, need to know
whether it reflects what the model actually uses. We audit the explanations of a 1D ResNet trained on PTB-XL end to
end, with every pass / fail criterion fixed before the first explanation was computed.
<!-- budget 0.6 pages -->
- Question: can a cardiologist trust the explanations that come with a deep 12-lead ECG classifier's prediction?
- Stakeholders: the cardiology service that reads explanations next to predictions; the regulatory team of a
  manufacturer that needs evidence for transparency, human oversight, accuracy and robustness.
- Regulatory frame: EU MDR; AI Act high-risk systems via Annex I (article numbering to be verified after Regulation
  (EU) 2026/1744 — open row in docs/decisions.md).
- Contributions (one line each): pre-registered evaluation battery; physically consistent perturbations (independent
  leads, derived limb leads regenerated); salience-vs-reliance artefact control; explanation-guided actions with
  before/after numbers.

# Data and Methods
<!-- budget 1.4 pages -->

## Data

Data card: docs/data_card.md. Numbers below are the fixed dataset facts (no model result).
- PTB-XL 1.0.3 [@wagner2022ptbxl; @wagner2020ptbxl] at 100 Hz, 10 s; superdiagnostic multi-label task (NORM, MI, STTC, CD, HYP) and diagnostic subclasses
  for localisation; PTB-XL+ 1.0.1 [@strodthoff2023ptbxlplus_data; @strodthoff2023ptbxlplus] features (glass-box) and ECGDeli fiducials (wave segments).
- Splits: folds 1-8 train; fold 9 split by patient into val_a (development) and val_b (conformal calibration);
  fold 10 test, used once after the freeze. Probe sets frozen in M2 (results/probe_ids.json, sha256 in PROGRESS.md).
- Localisation target LAFB = SCP code LAFB alone (D-016); the subclass model has a combined LAFB/LPFB output (limitation).

## Models and baselines
- resnet1d_wang (main, 5 seeds) and xresnet1d50 (3 seeds), re-implemented from the papers; trained on Kaggle GPUs
  (D-020; GPU runs are not bit-reproducible, CPU re-runs give the cross-device check).
- Glass-box: prevalence, LR (age + sex), elastic-net LR on Uni-G features (D-024 preprocessing), EBM.

## Explanation methods
- \Cref{tab:methods} lists the local methods by kind; \cref{fig:f1} shows the record, the seven lead groups and the
  wave segments every comparison uses.

| Method | Kind | Needs |
|---|---|---|
| Saliency, SmoothGrad | sensitivity | gradient (SmoothGrad: electrode-level noise) |
| Input x Gradient, IG (zero, low-pass, NORM beat) | contribution | gradient; IG: physically consistent baseline |
| Occlusion | contribution | replacement on the independent leads (interp) |
| Grad-CAM-1D | temporal | last convolutional block |
| random, input, edge | controls | none (references, not scored) |

Table: Local explanation methods (skeleton; final table in M15). \label{tab:methods}

![Audit overview: one PTB-XL record with its 12 leads, the seven lead groups (limb, V1-V6) and the ECGDeli wave
segments (skeleton figure F1 from M7). \label{fig:f1}](F1.pdf){width=95%}

## Evaluation battery
- Randomisation (cascading MPRT, label randomisation with R4, random logit), faithfulness (deletion / insertion under
  zero, mean, interp, infill; random floor; ROAR), robustness, agreement and stability, localisation against clinical
  lead-group x wave masks, complexity, amplitude tracking. Criteria and thresholds: PREREGISTRATION P2-P9 (D-021, D-023).

## Artefact control (salience vs reliance)
- Spike injected at electrode level before each R peak in CD-positive training records with rho in {0, 0.5, 0.9}.

## Deviations from the plan
- List from docs/decisions.md (compute move D-020; glass-box preprocessing D-024; ...). [TBD at freeze]

# Results
<!-- budget 2.2 pages -->

## Model performance [T1]

[TBD-FINAL] Macro AUROC of the main model on fold 10 with patient-bootstrap CI, next to the glass-box baselines (EBM,
elastic-net LR) and the trivial baselines.
- [TBD] macro AUROC with patient-bootstrap CI vs glass-box and trivial baselines; price of opacity.

## What the model uses [F2, F3]
- [CRITIC] class-wise group x wave profiles; grouped PFI; agreement with the glass-box region map (with the share of
  glass-box importance that maps to no cell).

## Do the explanations deserve trust? [F4, F5, F6, F7, T2]

[TBD-XAI] Randomisation (P2), faithfulness with the random floor and the informative-strategy flag (P3), IG
completeness on the relative pre-registered criterion with the absolute error as a non-pre-registered complement
(D-032), stability (P5), localisation (P6), labels (P9, D-021). The R4 caveat (D-031) is stated with P2.2.
- [TBD] randomisation, faithfulness (with the random floor and the informative-strategy flag), stability, localisation
  (plausibility is not faithfulness, P6.3); the T2 scorecard with the P9 labels.

## Salience vs reliance [F8]
- [TBD] P7.1 validity first; then P7.2 / P7.3 per method.

# Actions and Insights
<!-- budget 1.3 pages -->
- Lead reduction (KAR and ROAR) for wearables [F10, T3]; fairness audit and mitigation by sex and age [F11, T4];
  noise and pacemaker audit [T5]; calibration and conformal risk control [F12, T6].
- Domain-insight box for cardiologists (one paragraph; full sheet in docs/domain_insights.md). [CRITIC]

# Discussion
<!-- budget 0.9 pages -->
- Where explanations mislead (cases from the gallery), stakeholder misinterpretation risks, regulation (MDR, AI Act),
  limitations (algorithmic segmentation, combined LAFB/LPFB output, label noise, single dataset, GPU nondeterminism),
  ethics.

<!-- References (budget 0.5 pages): natbib list at the end, generated from report/references.bib -->
<!-- natbib list generated from report/references.bib; method papers added with the text -->
\nocite{pollard2026physionet}
