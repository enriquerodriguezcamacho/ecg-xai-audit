<!--
Report skeleton (M15 prep, 2026-11-23). Outline and page budget: docs/FIGURES.md ("Report outline", max 8 pages,
5-6 recommended, English). Format (LaTeX vs Markdown) is a human decision for docs/decisions.md: no TeX toolchain is
installed on the laptop (latexmk, pdflatex, pandoc absent), so this skeleton is Markdown and ports to report/main.tex.
Rules while filling it in:
- every number comes from results/final/*.csv (scripts/check_report_numbers.py, M15); development numbers (val_a,
  probe_val) are never reported as results;
- every claim about what the model uses goes through the xai-critic subagent first; its verdict is logged in PROGRESS.md;
- attributions are discussed at lead-group level (limb, V1..V6), never for a single limb lead;
- failed pre-registered criteria are reported as failed (docs/PREREGISTRATION.md); deviations are listed (§2.6).
[TBD] marks content that needs a result; [CRITIC] marks a claim that must be checked before it is written.
-->

# Can a cardiologist trust these explanations? An end-to-end audit of the explanations of a 12-lead ECG classifier

## 1 Introduction (0.6 p)
- Question: can a cardiologist trust the explanations that come with a deep 12-lead ECG classifier's prediction?
- Stakeholders: the cardiology service that reads explanations next to predictions; the regulatory team of a
  manufacturer that needs evidence for transparency, human oversight, accuracy and robustness.
- Regulatory frame: EU MDR; AI Act high-risk systems via Annex I (article numbering to be verified after Regulation
  (EU) 2026/1744 — open row in docs/decisions.md).
- Contributions (one line each): pre-registered evaluation battery; physically consistent perturbations (independent
  leads, derived limb leads regenerated); salience-vs-reliance artefact control; explanation-guided actions with
  before/after numbers.

## 2 Data and Methods (1.4 p)
### 2.1 Data
- PTB-XL 1.0.3 at 100 Hz, 10 s; superdiagnostic multi-label task (NORM, MI, STTC, CD, HYP) and diagnostic subclasses
  for localisation; PTB-XL+ 1.0.1 features (glass-box) and ECGDeli fiducials (wave segments).
- Splits: folds 1-8 train; fold 9 split by patient into val_a (development) and val_b (conformal calibration);
  fold 10 test, used once after the freeze. Probe sets frozen in M2 (results/probe_ids.json, sha256 in PROGRESS.md).
- Localisation target LAFB = SCP code LAFB alone (D-016); the subclass model has a combined LAFB/LPFB output (limitation).
### 2.2 Models and baselines
- resnet1d_wang (main, 5 seeds) and xresnet1d50 (3 seeds), re-implemented from the papers; trained on Kaggle GPUs
  (D-020; GPU runs are not bit-reproducible, CPU re-runs give the cross-device check).
- Glass-box: prevalence, LR (age + sex), elastic-net LR on Uni-G features (D-024 preprocessing), EBM.
### 2.3 Explanation methods
- Table: method x kind (contribution / sensitivity / temporal) x what it needs; controls random, input, edge. [F1]
### 2.4 Evaluation battery
- Randomisation (cascading MPRT, label randomisation with R4, random logit), faithfulness (deletion / insertion under
  zero, mean, interp, infill; random floor; ROAR), robustness, agreement and stability, localisation against clinical
  lead-group x wave masks, complexity, amplitude tracking. Criteria and thresholds: PREREGISTRATION P2-P9 (D-021, D-023).
### 2.5 Artefact control (salience vs reliance)
- Spike injected at electrode level before each R peak in CD-positive training records with rho in {0, 0.5, 0.9}.
### 2.6 Deviations from the plan
- List from docs/decisions.md (compute move D-020; glass-box preprocessing D-024; ...). [TBD at freeze]

## 3 Results (2.2 p)
### 3.1 Model performance [T1]
- [TBD] macro AUROC with patient-bootstrap CI vs glass-box and trivial baselines; price of opacity.
### 3.2 What the model uses [F2, F3]
- [CRITIC] class-wise group x wave profiles; grouped PFI; agreement with the glass-box region map (with the share of
  glass-box importance that maps to no cell).
### 3.3 Do the explanations deserve trust? [F4, F5, F6, F7, T2]
- [TBD] randomisation, faithfulness (with the random floor and the informative-strategy flag), stability, localisation
  (plausibility is not faithfulness, P6.3); the T2 scorecard with the P9 labels.
### 3.4 Salience vs reliance [F8]
- [TBD] P7.1 validity first; then P7.2 / P7.3 per method.

## 4 Actions and Insights (1.3 p)
- Lead reduction (KAR and ROAR) for wearables [F10, T3]; fairness audit and mitigation by sex and age [F11, T4];
  noise and pacemaker audit [T5]; calibration and conformal risk control [F12, T6].
- Domain-insight box for cardiologists (one paragraph; full sheet in docs/domain_insights.md). [CRITIC]

## 5 Discussion (0.9 p)
- Where explanations mislead (cases from the gallery), stakeholder misinterpretation risks, regulation (MDR, AI Act),
  limitations (algorithmic segmentation, combined LAFB/LPFB output, label noise, single dataset, GPU nondeterminism),
  ethics.

## References (0.5 p)
- PTB-XL (dataset and paper), PTB-XL+ (dataset and paper), PhysioNet (Pollard et al. 2026), benchmark (Strodthoff et
  al. 2021), method papers as cited in the module docstrings. Exact strings: data/CITATION.md of the Kaggle cache and
  the PhysioNet pages.
