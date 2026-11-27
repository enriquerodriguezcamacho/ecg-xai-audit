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
<!-- budget 0.6 pages -->

Deep 12-lead ECG classifiers reach high AUROC on public benchmarks [@strodthoff2021benchmark], and the heatmaps
that come with their predictions look convincing. A heatmap is a claim about the model: that the highlighted leads
and waves are what drove the output. Two readers have to decide whether to believe that claim. The cardiology service
sees an explanation next to a prediction and has to decide whether it supports or contradicts the suggested diagnosis.
The regulatory team of a manufacturer may cite explanations as evidence of transparency and human oversight for a
device under the EU Medical Device Regulation and, as a high-risk system through Annex I, under the AI Act (the
article references are checked against the consolidated text before submission). Both need to know whether the
explanation reflects what the model actually uses, not only whether it looks clinically plausible.

We therefore ask: **can a cardiologist trust the explanations of a deep 12-lead ECG classifier?** We audit, end to
end, the local explanations of a 1D ResNet trained on PTB-XL. Thresholds, criteria and clinical masks were
pre-registered before any explanation was computed; rules the pre-registration left open were added in a decision
log, each before the results it governs except one (D-033, fixed after negative development results that it cannot
change), and all are listed in \cref{tab:deviations}. Failed criteria are reported as failures. The audit contributes:
(i) a pre-registered battery of randomisation, faithfulness, robustness, stability and localisation checks, with
controls, that ends in a per-method trust label;
(ii) perturbations that respect ECG physics: every occlusion, deletion and noise edits the eight independent leads
and regenerates the four derived limb leads, and limb-lead evidence is only read at limb-group level;
(iii) a salience-vs-reliance control in which a synthetic artefact is planted with a known strength and the
model's use of it is measured by intervention, not by attribution [@lapuschkin2019cleverhans];
(iv) explanation-guided actions (lead reduction, fairness, noise robustness, calibrated prediction sets) with
before / after numbers.

# Data and Methods
<!-- budget 1.4 pages; deviations table counted separately -->

## Data

PTB-XL 1.0.3 [@wagner2022ptbxl; @wagner2020ptbxl] provides 21 799 ten-second 12-lead ECGs from 18 869 patients;
we use the 100 Hz version in mV and drop the 411 records without a superdiagnostic label. The main task is
multi-label classification of the five superclasses (NORM, MI, STTC, CD, HYP); a second model on the diagnostic
subclasses supplies the localisation targets (AMI, IMI, LAFB, among others). PTB-XL+ 1.0.1
[@strodthoff2023ptbxlplus_data; @strodthoff2023ptbxlplus] supplies the Uni-G features of the glass-box baselines and
the ECGDeli fiducial points that define six wave segments per beat (P, PR, QRS, ST, T, TP), with fixed fallback
windows around the R peak when fiducials are missing. Folds 1-8 are the training set. Fold 9 is split by patient into
val_a (model selection, thresholds, temperature, every explanation hyperparameter, the IG baseline and the lead
ranking) and val_b (only the calibration of the conformal sets). Fold 10 is the test set: it is used once, after
the models, methods and criteria are frozen. Explanations are computed on fixed probe sets drawn before any
explanation existed: 25 positives for each of MI, STTC, CD and HYP plus 25 NORM-only records from val_a
(development), and 50 + 50 likewise from fold 10 (final); a subclass probe set serves localisation.

## Models and baselines

The main model is resnet1d_wang [@wang2017resnet; @strodthoff2021benchmark] (R1, five seeds); xresnet1d50
[@he2019bagoftricks] is the second architecture (R3). Both were re-implemented from the papers and trained with
AdamW, OneCycle and early stopping on val_a macro AUROC, on random 2.5 s crops; evaluation and explanations use the
full 10 s record in one pass. Control runs: R4 (shuffled labels, 15 epochs, no early stopping) for label
randomisation, the subclass model R2, models trained on lead subsets (R5), with sex/age reweighting (R6),
electrode-level noise augmentation (R7), and with a planted artefact (R9, below). Inputs are z-scored per lead
with statistics fitted on train inside the model, so every explainer and perturbation works in mV. The glass-box
baselines are prevalence, a logistic regression on age and sex, an elastic-net logistic regression on the Uni-G
features and an EBM [@nori2019interpretml].

## Leads and physically consistent perturbations

III, aVR, aVL and aVF are linear combinations of I and II [@wagner2024explaining]. Occluding, deleting or adding
noise to one limb lead alone produces an impossible ECG, so every perturbation acts on the eight independent leads
(I, II, V1-V6) and regenerates the derived ones; noise is generated at electrode level. Attributions are compared
on seven lead groups (limb, V1, ..., V6) $\times$ time, and on the 7 $\times$ 6 lead-group $\times$ wave cells.
Removed signal is replaced by zero, the per-lead train mean, linear interpolation in time, or the same samples of a
real NORM donor ECG (infill).

## Explanation methods

\Cref{tab:methods} lists the local methods. All explain logits, not probabilities, for one (record, class) target.
Integrated Gradients (IG) [@sundararajan2017ig] is run with three baselines that all satisfy the limb identities:
zero, the record low-pass filtered at 0.5 Hz, and the median NORM beat of train placed at the record's R peaks
(0 mV between beats);
which one is the default was decided by a rule fixed before any result (D-030, D-032): exclude the replacement
strategies that share a reference signal with a baseline, keep the baselines that pass the completeness criterion
P3.6, choose the highest faithfulness improvement P3.1, and repeat with the mean strategy only as a robustness check.
Three controls (random map, the input itself, an edge detector) appear in every table but are not scored.
\Cref{fig:f1} shows a record, the lead groups and the wave segments.

| Method | Kind | Notes |
|---|---|---|
| Saliency [@simonyan2014saliency], SmoothGrad [@smilkov2017smoothgrad] | sensitivity | SmoothGrad: 32 samples of electrode-level noise |
| Input $\times$ Gradient [@shrikumar2016ixg], IG (zero, low-pass, NORM beat) | contribution | IG: 64 steps; a sample is re-run with 128 if $\lvert\delta\rvert > 0.01\,\lvert f(x) - f(b)\rvert$ |
| Occlusion [@zeiler2014occlusion] | contribution | lead group $\times$ 200 ms windows, interpolation |
| Grad-CAM-1D [@selvaraju2017gradcam] | temporal | last convolutional block; compared over time only |
| random, input, edge | controls | references, not scored |

Table: Local explanation methods. \label{tab:methods}

![Audit overview: one PTB-XL record with its 12 leads, the seven lead groups (limb, V1-V6) and the ECGDeli wave
segments. \label{fig:f1}](F1.pdf){width=95%}

## Evaluation battery and trust label

Most checks have a pre-registered threshold (P2-P6; a few are reported descriptively) and a patient-level
bootstrap where it applies.
*Randomisation* [@adebayo2018sanity]: maps should change when the weights are re-initialised from the head down
(cascading MPRT, P2.1), when the model is trained on shuffled labels (R4, P2.2), and when another class is
explained (random logit). *Faithfulness* [@petsiuk2018rise; @hooker2019roar]: deletion and insertion curves over
7 lead groups $\times$ 100 chunks of 100 ms, under each replacement strategy, compared with a floor of ten random
orderings (P3.1), excluding samples whose output barely moves when everything is removed ($|f(x) - f(b)| < 0.1$);
a replacement strategy counts as informative only if at least one non-control method is faithful under it (P3.2);
IG completeness (P3.6). *Robustness and amplitude tracking* (P4), *agreement and stability* across methods, seeds
and architectures (P5), and *localisation* of subclass maps against clinical lead-group $\times$ wave masks (P6),
which measures plausibility, not faithfulness. A rule in fixed order turns the results into one label per method:
trustworthy (within this audit), use with caution, or not trustworthy (P9).

## Salience vs reliance

A one-sample, 1.5 mV spike is added at the left-leg electrode 40 ms before each R peak in a fraction of the training
and val_a records, correlated with the CD label with strength $\rho \in \{0, 0.5, 0.9\}$ (R9, two seeds each). On
the same probe records with and without the spike we measure how much attribution falls on it (coverage ratio,
CR) and how much the model reacts to it by direct intervention ($\Delta$logit, and the CD AUROC change on val_a).
The intervention is the ground truth for reliance. The control is valid if the $\rho = 0$ model ignores the spike
and the $\rho = 0.9$ model uses it (P7.1); a method is flagged if, at $\rho = 0$, the lower CI bound of its
median CR exceeds 1, i.e. it highlights a spike the model ignores (P7.2), and tracks reliance if CR rises with $\rho$ and follows $|\Delta \mathrm{logit}|$ (P7.3).

## Compute and reproducibility

Models were trained on Kaggle GPUs (R4b on the DGX); the official explanations, the battery and the remaining
compute run on one GPU of a DGX with TF32 off and deterministic kernels; they are compared with an independent CPU
computation under tolerances fixed before the GPU results existed (D-035, D-037). On the development probe sets,
38 of 44 stored maps (run $\times$ method) are within tolerance. Saliency on all four runs and Input $\times$
Gradient on two do not reproduce at the pre-registered $10^{-3}$ bound (99th percentile of the per-sample relative
difference up to $6.9 \times 10^{-3}$), which we report as a reproducibility failure. A complementary analysis that
was not pre-registered (D-042) shows where the failure sits: for the typical sample the largest difference is
$4 \times 10^{-7}$ of the map maximum (float precision), and the bound is exceeded by 2 to 7 samples per map; the
CPU and GPU maps keep a Spearman correlation of at least 0.9997 and the same top-10 % elements (overlap at least
0.998), and the differing elements are not concentrated on near-zero gradients. No store-only metric differs by more
than 0.01 (largest difference $6 \times 10^{-4}$ over 401 medians) and no P3.6 or P4.2 flag changes: no metric or
verdict compared across devices changes (checks that recompute maps, such as MPRT, ran on the GPU only). Development
results (val_a, probe_val) only fix the choices of \cref{tab:deviations}; reported numbers come from fold 10 unless a caption
says otherwise.

## Deviations and clarifications

\Cref{tab:deviations} lists the changes to, and the rules added to, the pre-registered plan that bear on the
reported results, with the decision that records them in the project log (process-only decisions are omitted); none
changes a threshold or a mask.

| Topic | What was decided (decision) | Seen results? |
|---|---|---|
| Compute and grid | CPU compute with a reduced grid and architectures by role (D-007, D-008); the one edit of the pre-registration, clarifying P1.1, P1.2, P1.4, P5.3, P8.1, P8.2 without changing a threshold (D-009) | no |
| Segments and noise | ECGDeli consensus segments with fixed fallbacks (D-011); noise and replacement details (D-013) | no |
| MPRT blocks | six randomisation groups of resnet1d_wang define "head + stage4" in P2.1 (D-014) | no |
| Localisation target | LAFB is the SCP code LAFB alone; the subclass model has one LAFB/LPFB output (D-016, D-019) | no |
| NORM-beat template | median NORM beat from a 2 000-record train subsample (D-019) | no |
| Probe sets | 25 per class + 25 NORM-only (development), 50 + 50 (final) (D-017) | no |
| Compute | training moved from the laptop CPU to Kaggle GPUs (D-020, D-022, D-026-D-029); explanations and battery to a DGX GPU (D-035) | compute timings and CPU runs only |
| GPU numerics | TF32 off, deterministic kernels (one pooling backward with warn-only, shown bit-identical), torch 2.14.1 instead of 2.15 on the DGX (D-037) | no (stage-a device tests; logged after the GPU runs) |
| Seed and architecture comparisons | GPU runs only; CPU runs are the cross-device check (D-028) | no |
| Scorecard rules | P3.3 "partially", label order, "trustworthy" needs an evaluated, non-flagging P7.2 (D-021) | no |
| Faithfulness rules | deletion AND insertion; mean of per-sample AUCs; P2.1 "inconclusive" when pass and fail both hold (D-023) | no |
| Glass-box preprocessing | missingness, clipping and collinearity filter before the elastic-net LR (D-024) | no |
| IG baseline | selection rule (D-030) and mean-only robustness check; absolute completeness error reported as a non-pre-registered complement (D-032) | no evaluation result (5-pair smoke only) |
| Label randomisation | R4 does not memorise its shuffled labels; exploratory R4b that does (D-031); R4 stays the pre-registered P2.2 run | R4 training curves and val_a AUROC |
| Seed pooling P8.3 / P8.4 | seed mean plus pooled bootstrap CI (D-033) | yes, per-seed development results (all negative) |
| Seed pooling P7 | conjunctive over the two seeds; disagreement = inconclusive (D-036) | no R9 result (after the GPU explanations) |
| Conformal API | MAPIE controller signature fixed before use (D-034) | no |
| CPU vs GPU | reproducibility tolerances for maps and store-only metrics (D-035) | no |

Table: Deviations from and clarifications of the pre-registered plan. "Seen results?" says whether any result
the decision could depend on existed when it was taken. \label{tab:deviations}

# Results
<!-- budget 2.2 pages. [NUM] = a number filled in from the official (DGX GPU / fold-10) outputs; no development
number is written here before the official import (scripts/import_dgx.py) -->

## Model performance [T1]

[TBD-FINAL] Macro AUROC of the main model on fold 10 with patient-bootstrap CI, next to the glass-box baselines (EBM,
elastic-net LR) and the trivial baselines.
- [TBD] macro AUROC with patient-bootstrap CI vs glass-box and trivial baselines; price of opacity.

## What the model uses [F2, F3]
- [CRITIC] class-wise group x wave profiles; grouped PFI; agreement with the glass-box region map (with the share of
  glass-box importance that maps to no cell).

## Do the explanations deserve trust? [F4, F5, F6, F7, T2]

**Label randomisation** (development, probe_val, $n = 125$; to be replaced by probe_test in M14). The
pre-registered control R4 barely fitted its shuffled labels (train macro AUROC on them 0.555, $n = 17\,084$), so a P2.2 pass against R4 is weak evidence that a method
depends on the learned labels; a P2.2 failure would still count (D-031). P2.2 is reported on R4, as pre-registered,
with this caveat. The exploratory R4b memorised its shuffled labels (train macro AUROC on them 0.982, train loss 0.11 after
100 epochs, 0.479 on the true labels) and gives a stronger, exploratory contrast; it also differs from R1 in input length (full records),
regularisation (no weight decay), epochs (100), device and seed count, which the comparison cannot separate from the
labels. Against R4b the median map similarity (Spearman of $|A|$) changes little for most methods ($-0.03$ to
$+0.07$; e.g. Saliency 0.24 $\to$ 0.30, IG-low-pass 0.50 $\to$ 0.56), but Grad-CAM-1D rises from $-0.01$ to 0.22
(paired patient-bootstrap CI of the change [0.19, 0.28]). Its P2.2 pass against R4 becomes inconclusive against
R4b, and IG-zero, IG-NORM-beat and Input $\times$ Gradient move from inconclusive to fail (changes of $+0.02$ to
$+0.07$ that cross the 0.5 fail bound). The Grad-CAM-1D rise is in the similarity of $|A|$ only; its signed
similarity stays near 0 ($-0.03$).

**IG completeness and the default baseline** (development probe sets, where the baseline was chosen). On the four
evaluated runs, P3.6 fails for IG-zero on R1 s0, R2 and R3 (7 of 125, 5 of 90 and 22 of 125 samples above the
bound; on R1 s0 and R2 one sample over the 5 % allowance) but passes on R1 s1 (4 of 125); it fails for IG-low-pass on
R3 (23 of 125); IG-NORM-beat passes on all four. The failing samples have a small logit gap $|f(x) - f(b)|$ (on R1 s0,
median 0.38 against 2.23 for all samples), where the relative criterion is ill-conditioned; the absolute completeness
error (D-032) of IG-zero on R1 s0 has median 0.004 and 95th percentile 0.015 logit. On R1 s0, IG-zero has the
highest P3.1 score (4.42) but is ineligible under D-030 because it fails P3.6; IG-low-pass is the default IG (P3.1
4.31 vs 3.01 for IG-NORM-beat), and the mean-only robustness check selects the same baseline. The other two baselines
are reported as a sensitivity analysis.

[TBD-XAI] Randomisation (P2.1), faithfulness with the random floor and the informative-strategy flag (P3), stability
(P5), localisation (P6, plausibility is not faithfulness), labels (P9, T2).

## Salience vs reliance [F8]
- [TBD] P7.1 validity first (both seeds, D-036); then P7.2 / P7.3 per method, per seed and pooled.

# Actions and Insights
<!-- budget 1.3 pages -->
- Lead reduction (KAR and ROAR) for wearables [F10, T3]; fairness audit and mitigation by sex and age [F11, T4];
  noise and pacemaker audit [T5]; calibration and conformal risk control [@angelopoulos2024crc] [F12, T6].
- Domain-insight box for cardiologists (one paragraph; full sheet in docs/domain_insights.md). [CRITIC]

# Discussion
<!-- budget 0.9 pages -->
- On the main model, the baseline with the best faithfulness score narrowly failed the pre-registered completeness
  check and the pre-declared rule chose another; the outcome depends on a few samples with a small logit gap and on
  the seed, so a faithfulness ranking alone should not fix an IG baseline.
- A shuffled-label control that does not fit its labels can make a label-randomisation pass uninformative. Here the
  memorising R4b changed the similarities of most methods little, but it turned the only P2.2 pass (Grad-CAM-1D) into
  inconclusive and three inconclusive verdicts into fails. With one seed per control and differences in input length,
  regularisation and epochs, this shows that the P2.2 verdicts depend on the control model; it does not show that
  Grad-CAM-1D in particular depends on the learned labels.
- Where explanations mislead (cases from the gallery), stakeholder misinterpretation risks, regulation (MDR, AI Act),
  limitations (algorithmic segmentation, combined LAFB/LPFB output, label noise, single dataset), ethics.

<!-- References (budget 0.5 pages): natbib list at the end, generated from report/references.bib -->
<!-- natbib list generated from report/references.bib; method papers added with the text -->
\nocite{pollard2026physionet}
