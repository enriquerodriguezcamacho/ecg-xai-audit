<!--
Report v2 (M15). Markdown + pandoc + xelatex (D-025), max 8 pages. Numbers from results/final, the fold-10 probe-set
batteries, results/overfit, results/cases and the exploratory post-hoc tables, checked by
scripts/check_report_numbers.py; development numbers are named as such in the sentence.
Attributions are discussed at lead-group level (limb, V1-V6), never for a single limb lead.
-->

# Introduction

A deep 12-lead ECG classifier reaches a macro AUROC of about 0.93 on PTB-XL [@strodthoff2021benchmark], and the heatmaps
that come with its predictions look convincing. A heatmap, though, is a claim about the model: that the highlighted
leads and waves drove the output. The stakeholder I have in mind is a cardiologist who reviews ECGs that the model
has already labelled, in a hospital ECG service or a remote-reading programme. The model's output is a set of
diagnostic classes for the record; the explanation is meant to help the cardiologist decide whether to accept a
suggested diagnosis, look again, or reject it. A manufacturer may also cite such maps as evidence of transparency
and human oversight under the EU Medical Device Regulation and the AI Act. Neither reader can tell from the picture
whether it shows what the model uses or only what looks clinically plausible.

This report asks whether that cardiologist can trust the explanations, for one concrete model. I trained a 1D ResNet
on PTB-XL, explained it with six attribution methods (eight configurations, since Integrated Gradients runs with
three baselines) and two global methods, and tested the explanations against criteria I pre-registered before
computing the first one (\cref{fig:summary}). Perturbations are algebraically consistent across the 12 leads; a planted artefact measures
reliance by intervention rather than by attribution [@lapuschkin2019cleverhans]; and the explanations drive actions,
each with a before/after number. With this battery and these sample sizes, no explanation configuration meets all
the pre-registered criteria for a cardiologist to trust it as it is, while the model discriminates well, has a low
calibration error, and an interpretable model reaches a comparable macro AUROC.

![Summary of the audit. (a) Data protocol: folds 1–8 train the models; fold 9 is split by patient into val_a (model
selection, thresholds, every explanation choice, development probe sets) and val_b (conformal calibration only); fold
10 is opened once, after everything upstream was frozen. (b) What the model sees: the first 2.5 s of the training
record with ecg_id 7 (the first NORM-only training record with a clean ECGDeli delineation), in mV,
1.25 mV between traces, with the ECGDeli wave segments shaded (P, PR, QRS in blue, ST, T; TP unshaded). Explanations
are compared on seven lead groups: the limb group and V1–V6. Perturbations edit the eight independent leads (black)
and regenerate III, aVR, aVL and aVF (grey) from I and II. (c) The battery: six pre-registered families of checks
feed a fixed rule (P9) that gives each method one label. (d) Actions on fold 10, before (grey) and after (blue):
eight independent leads against twelve (macro AUROC, 95 % CI); largest female-male true-positive-rate gap for R1,
reweighted training (R6) and a ThresholdOptimizer (TO), one point per seed; expected calibration error before and
after temperature scaling; conformal recall overall, for women (F, vermillion) and men (M) against the 0.9 target.
\label{fig:summary}](fig1_summary.pdf){width=100%}

# Data and Methods

**Data and task.** PTB-XL 1.0.3 [@wagner2022ptbxl; @wagner2020ptbxl]
(\href{https://physionet.org/content/ptb-xl/1.0.3/}{physionet.org/content/ptb-xl/1.0.3}) has 21 799 ten-second
12-lead ECGs from 18 869 patients. PTB-XL+ 1.0.1 [@strodthoff2023ptbxlplus_data; @strodthoff2023ptbxlplus]
(\href{https://physionet.org/content/ptb-xl-plus/1.0.1/}{physionet.org/content/ptb-xl-plus/1.0.1}) supplies the Uni-G
features of the glass-box baselines and the ECGDeli [@pilia2021ecgdeli] fiducials that cut each beat into six wave
segments. The task is
multi-label: the input is one record at 100 Hz, a $12 \times 1000$ array in mV; the output is five probabilities, one
per superdiagnostic class: normal ECG (NORM), myocardial infarction (MI), ST/T change (STTC), conduction
disturbance (CD) and hypertrophy (HYP). The main metric is the macro AUROC, as in the benchmark; F1 at
thresholds chosen on val_a is reported next to it. I drop the 411 records without a superclass. Each lead is
z-scored with statistics from the training folds; models train on random 2.5 s crops and every evaluation and
explanation uses the full 10 s record. Folds and probe sets are those of \cref{fig:summary}a; the probe sets hold 25
records per abnormal class plus 25 NORM-only records from val_a (development) and 50 + 50 from fold 10, drawn before
any explanation existed. A second model predicts the subclasses that localisation needs: anterior and inferior MI (AMI, IMI), left anterior
fascicular block (LAFB), complete left and right bundle branch block (CLBBB, CRBBB) and left ventricular hypertrophy
(LVH).

**Models.** The main model is resnet1d_wang [@wang2017resnet; @strodthoff2021benchmark] with five seeds (R1);
xresnet1d50 [@he2019bagoftricks] is the second architecture (R3) and a subclass model (R2) serves localisation. I
re-implemented both from the papers and trained them with AdamW, one-cycle scheduling and early stopping on the
val_a macro AUROC. Control and intervention runs: R4 (shuffled labels), R4b (shuffled labels, trained to memorise),
R5 (lead subsets), R6 (sex × age reweighting), R7 (electrode-level noise augmentation) and R9 (planted artefact). The
glass-box baselines are a prevalence model, a logistic regression on age and sex, an elastic-net logistic regression
on Uni-G features and an explainable boosting machine (EBM) [@nori2019interpretml].

**Algebraically consistent perturbations.** III, aVR, aVL and aVF are linear combinations of I and II
[@wagner2024explaining]. Editing one limb lead alone produces an ECG that cannot exist, so every perturbation edits
the eight independent leads in mV and regenerates the other four before the per-lead z-score, which the model applies
internally; noise is generated at electrode level. This keeps the 12 leads consistent with each other; it does not
make a perturbed record physiologically realistic. Removed signal is
replaced by zero, the training mean, linear interpolation or the same samples of a real NORM record (infill).

**Explanations.** \cref{tab:methods} lists the techniques and why each fits a 12-lead ECG; the attribution
methods were proposed for images and run here on 1D signals. Local maps explain the logit of one (record, class)
pair. A random map, the input itself and an edge detector are controls: they appear in
every table and get no label. The default IG baseline was chosen on development data by a rule fixed in advance:
keep baselines that pass completeness, take the best faithfulness score.

| Technique | Scope | Why it fits a 12-lead ECG | What limits its reading |
|------------------------------------------|---------|--------------------------------------------------|-----------------------------------|
| Saliency [@simonyan2014saliency], SmoothGrad [@smilkov2017smoothgrad] | local | per sample and lead; SmoothGrad averages over electrode noise | a sensitivity, not a contribution |
| Input × Gradient [@shrikumar2016ixg] | local | signed contribution (logit units), sums over a lead group | follows amplitude; no completeness |
| Integrated Gradients [@sundararajan2017ig]: zero, low-pass (0.5 Hz), median NORM beat | local | adds up to the logit change; two baselines built from ECG signal | baseline-dependent; may not converge |
| Occlusion [@zeiler2014occlusion], 200 ms × lead group | local | removes chunks through the eight independent leads | coarse; replacement-dependent |
| Grad-CAM-1D [@selvaraju2017gradcam] | local | time profile of the last convolutional block | no lead resolution |
| Grouped permutation importance | global | permutes whole lead groups; model-agnostic | limb group holds two leads |
| Wave ablation | global | removes one ECGDeli wave per beat, as a cardiologist reads | delineation-dependent |
| EBM on Uni-G features | transparent | additive terms on measured ECG features | features from an unaudited pipeline |

Table: Explanation techniques. \label{tab:methods}

**Evaluation.** Each check has a pre-registered threshold and a patient-level bootstrap where it applies
[@hedstrom2023quantus]. Randomisation [@adebayo2018sanity]: maps should change when weights are re-initialised from
the top down (MPRT, P2.1), when the model is trained on shuffled labels (P2.2), and when another class is explained
(P2.3). Faithfulness [@petsiuk2018rise; @hooker2019roar]: deletion and insertion curves over lead-group chunks of
100 ms against ten random orderings (P3.1); a replacement strategy counts only if some method is faithful under it
(P3.2); IG completeness (P3.6). Robustness to electrode noise (P4.1) and amplitude tracking (P4.2); agreement between
methods, seeds and architectures (P5); localisation of subclass maps in clinical lead-group × wave masks (P6), which
measures plausibility, not faithfulness. A fixed rule turns the verdicts into one label per method (P9):
trustworthy (within this audit), use with caution, or not trustworthy. All thresholds were fixed a priori and none
was calibrated on data. P2.1 passes below a median Spearman of 0.2 after the top two blocks and fails above 0.5 after
all of them, and P7.1 asks for less than 0.1 logit and 0.005 AUROC at $\rho = 0$ and more than 0.5 logit at
$\rho = 0.9$; neither cites an external reference. P4.1's bound of 0.5 is marked in the pre-registration as an
engineering judgement.

**Salience vs reliance.** A one-sample 1.5 mV spike is added at the left-leg electrode 40 ms before each R peak in part
of the training records, correlated with the CD label with strength $\rho \in \{0, 0.5, 0.9\}$ (R9, two seeds each).
On the same probe records with and without the spike I measure how much attribution falls on it (coverage ratio, CR)
and how much the model reacts ($\Delta$logit). The control is valid if the $\rho = 0$ model ignores the spike and the
$\rho = 0.9$ model uses it (P7.1); a method is flagged if it marks a spike the model ignores (P7.2).

**Compute, software and use of AI.** Training ran on Kaggle GPUs; explanations, the battery and the frozen
evaluation on one DGX GPU with deterministic kernels, checked against a CPU run with tolerances fixed in advance. The
code uses PyTorch, Captum [@kokhlikyan2020captum] (Saliency, Input × Gradient, IG and Grad-CAM-1D; SmoothGrad and
occlusion are my own), MAPIE, fairlearn, interpret and scikit-learn; exact versions are in requirements.txt. I wrote
the code with Claude Code, a generative AI assistant, under versioned guards (hooks that keep fold 10 closed and the
pre-registration frozen, and reviewer agents); the design, the analysis and the decisions are mine.

**Deviations.** No threshold or mask was changed. Two decisions came after results were seen: an extra
label-randomisation control (R4b), because R4 did not fit its shuffled labels, and pooling the fairness and noise
results over seeds, when every per-seed result was already negative. The analyses marked exploratory never replace a
pre-registered verdict. The full log is in docs/decisions.md.

# Results

All numbers come from fold 10 (2 158 records, 1 877 patients; explanations on 250 probe records and 180 subclass
records) unless a sentence says development. Intervals are patient-level bootstrap 95 % CIs.

## The model, its baselines and overfitting

The main model matches the published benchmark: macro AUROC 0.927 averaged over five seeds, inside the 0.921–0.930
reference (P1.2 holds; \cref{tab:t1}). It fits its training records better than new ones (mean macro AUROC 0.961 on its training folds, 0.936 on val_a and 0.927 on fold 10), and
early stopping halted training after 22–28 epochs, at the best val_a epoch 17–24. Per class, the five-seed mean AUROC is
0.946 for NORM, 0.932 for MI, 0.934 for STTC, 0.919 for CD and 0.905 for HYP, and the macro F1 at val_a thresholds is
0.740–0.747 (seeds 0–2). The EBM on Uni-G features reaches 0.931; paired on the same patients, the EBM minus the
five-seed CNN mean is $+0.004$ (CI $-0.0004$ to $0.008$, exploratory): a comparable observed macro AUROC;
equivalence was not tested. Its terms are examined under Actions. The shuffled-label controls are at chance (R4 0.536, R4b 0.498).

| Model | Train (seed range) | val_a | Fold 10 | Fold 10, seed range | Fold 10, patient 95 % CI (seed 0) |
|------------------------------------|----------------------|--------|---------|---------------------|------------------------|
| R1 resnet1d_wang, seeds 0–4 (mean) | 0.961 (0.956–0.971) | 0.936 | 0.927 | 0.927–0.928 | 0.919–0.935 |
| R3 xresnet1d50, seeds 0–2 (mean) | | | 0.929 | 0.928–0.931 | 0.922–0.936 |
| EBM on Uni-G features | | | 0.931 | one fit | 0.924–0.938 |
| Elastic-net LR on Uni-G features | | | 0.913 | one fit | 0.904–0.921 |
| LR on age and sex / prevalence | | | 0.687 / 0.500 | one fit | |

Table: Macro AUROC. \label{tab:t1}

## The trust scorecard

No configuration meets all the pre-registered criteria, so none is labelled "trustworthy" or "use with caution"
(\cref{tab:t2}). The basis differs. IG and occlusion fail weight randomisation (P2.1). Saliency and SmoothGrad are
faithful and stable, but both randomisation checks came out inconclusive, and the artefact control that could have
lifted them could not be evaluated: their reliability is not established rather than shown to be absent, which is
partly a limit of the methods and partly of the protocol. "Use with caution" needs a pass on P2.1 or P2.2 together
with at least partial faithfulness; Grad-CAM-1D is the only method that passes P2.2, against R4 only, and it is not
faithful under any replacement strategy. Every method is "robust" by P4.1.

| Method | P2.1 | P2.2 | P3.3 | P3.6 | P5.2 | Label | Basis |
|--------------------|----------|----------|--------------|------|------------|-----------------|------------------------------------------------|
| Saliency | inconcl. | inconcl. | faithful | n/a | stable | not trustworthy | randomisation inconclusive; P7 not evaluable |
| SmoothGrad | inconcl. | inconcl. | faithful | n/a | stable | not trustworthy | randomisation inconclusive; P7 not evaluable |
| Input × Gradient | inconcl. | inconcl. | partially | n/a | not stable | not trustworthy | randomisation inconclusive |
| IG-zero | fail | inconcl. | partially | pass | not stable | not trustworthy | fails P2.1 |
| IG-low-pass | fail | fail | partially | pass | stable | not trustworthy | fails P2.1 and P2.2 |
| IG-NORM-beat | fail | inconcl. | partially | pass | not stable | not trustworthy | fails P2.1 |
| Occlusion | fail | fail | partially | n/a | stable | not trustworthy | fails P2.1 and P2.2 |
| Grad-CAM-1D | inconcl. | pass | not faithful | n/a | not stable | not trustworthy | passes P2.2 but not faithful |

Table: Trust scorecard on fold 10 (R1 s0). P2.1: maps change when the weights are re-initialised from the top down;
P2.2: maps of R1 and of a model trained on shuffled labels differ; P3.3: deletion and insertion beat random orderings
under all (faithful), some (partially) or none of the informative replacement strategies; P3.6: IG completeness on R1
s0; P5.2: median Spearman between seeds of at least 0.7. P4.1 is "robust" and P7.2 "inconclusive" for every method.
\label{tab:t2}

## Sanity checks

After every block is re-initialised, the median Spearman correlation between original and randomised maps is still
0.50–0.54 for IG, Input × Gradient and occlusion, and 0.27 for Saliency and SmoothGrad (\cref{fig:sanity}a).
Grad-CAM-1D ends lowest (0.11) but does not drop early enough to pass. A large part of the ranking of $|A|$ is shared
with a random network, the failure Adebayo et al. described for images [@adebayo2018sanity]. Explaining another
class gives similarities of 0.56–0.70: the maps depend on the class asked about, but not much.

Label randomisation needs a control that has learned noise. R4 barely fitted its shuffled labels (train macro AUROC
on them 0.555), so a P2.2 pass against it is weak evidence; R4b memorised them (0.982). Against R4b four verdicts
change: Grad-CAM-1D's pass becomes inconclusive (similarity 0.21, paired CI of the change 0.18–0.26), IG-zero and
IG-NORM-beat go from inconclusive to fail, and occlusion from fail to inconclusive.

![Randomisation checks on fold 10 (R1 s0, 250 probe records). (a) Cascading randomisation: median Spearman
correlation of $|A|$ with the original map as blocks are re-initialised from the head down; blue lines are Saliency
and SmoothGrad (squares, overlapping) and Grad-CAM-1D. (b) Correlation with the maps of R4, trained on shuffled
labels. (c) Correlation with the map of a randomly chosen other class. Lower means the map depends more on the
parameters, labels or class; boxes show quartiles and the blue line the median.
\label{fig:sanity}](fig2_sanity.pdf){width=100%}

## Faithfulness, completeness, robustness and agreement

All four replacement strategies are informative (P3.2). Records whose output barely moves when the whole record is
replaced are excluded and counted: 249, 246, 246 and 247 of 250 remain under zero, mean, interpolation and infill.
Saliency and SmoothGrad beat the random floor under all four, IG, Input × Gradient and occlusion under some, and
Grad-CAM-1D under none. IG-zero and IG-low-pass fail completeness on some runs (R1 s3, R3, R2); IG-NORM-beat
passes everywhere.

Every method is "robust" by P4.1, the controls included, so the bound does not separate methods. Relative to the
input-copy control (exploratory), the maps change 2.1–3.2 times as much for occlusion, Grad-CAM-1D and IG and
4.9–7.8 times as much for SmoothGrad, Input × Gradient and Saliency. Saliency and SmoothGrad are the most stable
across five seeds (median Spearman 0.91 at lead-group × wave level) and across architectures (0.87); Grad-CAM-1D
barely agrees across architectures (0.16). Methods agree only moderately with each other (mean Spearman 0.55)
[@krishna2022disagreement], about as much as IG agrees with the model-agnostic edge map (0.51–0.62).

## Localisation and salience vs reliance

IG with any baseline puts more relevance inside the clinical mask than a uniform map for all six subclasses
(coverage ratio CI above 1; $n = 30$ per subclass), but so does the random control for four subclasses and the edge
detector for five: a lead group sums its leads, so the limb group adds six leads while each precordial group has one.
Divided by random maps grouped the same way (exploratory), IG-low-pass stays 1.8–9.7 times above random for every
subclass, yet the edge detector is about as high for AMI, CLBBB and LVH. This is plausibility, not faithfulness.

The artefact control did not work as designed. At $\rho = 0.9$ the model relies heavily on the spike (median
$|\Delta\mathrm{logit}|$ 5.7 and 7.8 in the two seeds). At $\rho = 0$ the population CD AUROC does not move
($-0.001$ and $-0.002$ on val_a), but the median $|\Delta\mathrm{logit}|$ on the probes is 0.13 and 0.15, above the
pre-registered 0.1, so P7.1 fails and P7.2 is inconclusive for every method. Descriptively, every method gives the
spike more relevance as $\rho$ grows, IG most steeply (up to 11 times its share at $\rho = 0.9$), and IG, Input x
Gradient, occlusion and Grad-CAM-1D already over-mark it at $\rho = 0$ (1.3–4.2 times its share).

## Local explanations: two cases

The case in \cref{fig:local}a was picked by a fixed rule: among the 50 MI probe records, the one with the highest MI
probability (0.9995) among those the model calls MI, so it is an easy case. In the full record lead I is upright, II
small, noisy and mostly negative, III and aVF deeply negative (an inferior pattern that also fits a left axis
deviation), and V1–V2 show rS complexes with the transition around V3–V4. IG-low-pass and occlusion put 42 % and 58 %
of their relevance on the limb group and about 18 % on V2; IG concentrates on the QRS (56 %), Saliency spreads over
P, ST and T (QRS 18 %), and Grad-CAM-1D marks the QRS times in every lead group alike. The edge control also puts 68 %
on the QRS and 20 % on V2; only the limb emphasis exceeds it. The limb row pools six leads (two independent, four
derived), so it cannot say whether II, III and aVF or I and aVL drove the score, and the V2 weight falls on an rS
complex that is not diagnostic by itself: the maps agree on where to look, not on why. Panel b shows attribution at
its best, with a single-point cause: the spike lifts the CD logit of the $\rho = 0.9$ model from $-2.9$ to 2.0, and
IG-low-pass puts its largest limb-group values on the spike samples. The second case, picked by another fixed rule
(not shown), is the MI record the model misses nearest its threshold (MI probability 0.440 against 0.462; it calls the record
NORM). IG-low-pass still puts 57 % of its relevance on the limb group and 75 % on the QRS, while occlusion spreads it
over the limb group (29 %), V1 (19 %) and V5 (16 %): on a missed case the two methods do not agree even on where to
look.

![Local explanations. (a) Fold-10 probe record ecg_id 12870, picked by a fixed rule: the MI probe record with the highest MI probability of R1 s0 (0.9995) among those it predicts as MI. Rows: lead II and V2 with the waves shaded (P, PR, QRS in blue, ST,
T); then the group-time maps of four methods for the MI logit, one row per lead group (limb, V1–V6). Signed maps:
purple supports, orange opposes; Saliency is unsigned; symmetric limits at the 99th percentile of $|A|$ per map. (b) The R9 model with $\rho = 0.9$ (seed 0) on the first CD record of the fold-10 probe list (ecg_id 65).
Top: lead II with the planted spike (dotted vermillion lines). Bottom: IG-low-pass relevance of the limb group for the
CD logit with and without the spike, scaled by the largest absolute value with the spike.
\label{fig:local}](fig3_local.pdf){width=100%}

## Global explanation and explanations by sex

By grouped permutation the limb group carries most of the evidence for every class (AUROC drop 0.13–0.19 for NORM,
MI, STTC and CD, 0.09 for HYP; \cref{fig:global}a). Removing one wave at a time, the QRS complex matters most for CD
(0.36), MI (0.17) and HYP (0.14) and the T wave for STTC (0.14; \cref{fig:global}b). Among the chest leads V1 matters
most for CD (0.10) and V5 for HYP (0.07).

![Global explanation on fold 10 (R1 s0, 2 158 records). (a) Drop in AUROC when one lead group is permuted across
records (mean of 10 repeats). (b) Drop in AUROC when one wave is removed from every beat by linear interpolation.
(c) EBM shape function (exploratory): contribution of the R′ amplitude in V1 to the CD logit. (d) The six largest
EBM term contributions to the MI logit of the record of \cref{fig:local}a (× marks an interaction term).
\label{fig:global}](fig4_global.pdf){width=100%}

**Explanations by sex (exploratory).** On the 250 probe records (122 from women, 128 from men), compared within
each probe class, IG-low-pass puts more of its relevance on the ST segment for women (share 0.113 against 0.092;
difference 0.021, CI 0.011 to 0.033, $p < 0.002$, significant after Holm correction across waves) and less on V4
(0.092 against 0.104, also significant); the share of the limb group barely differs (0.016, CI $-0.003$ to 0.038).
Within single classes, with 17 to 33 records per sex, no difference survives the correction: n is too small to say
more per class. The input control (the absolute signal per group; for the limb group, lead II) shifts the same way
for women (ST share 0.100 against 0.089; difference 0.011, CI 0.005 to 0.017, significant after correction), about
half of IG's shift; this check was added after the IG result was seen. At least part of the ST shift is therefore in
the signal; whether the rest reflects the model was not tested, and a difference in maps would not show different
evidence in any case.

# Actions and Insights

**Model improvement: redundant features and spurious correlations.** III, aVR, aVL and aVF are redundant by
construction. A model on the eight independent leads loses $-0.005$ macro AUROC (CI $-0.009$ to $-0.002$), just
outside the pre-registered equivalence margin (P8.2 fails). The IG ranking of independent leads (II, I, V2, V1, V3, V5,
V4, V6, fixed on development data) recovers the clinical sets {I, II} and {I, II, V2}. Retrained on three leads, that
set beats random three-lead subsets ($+0.020$, CI $0.013$ to $0.028$), the only size of four where P8.1 holds, and
both random draws there lacked a limb lead. Without retraining, XAI-ranked subsets beat random ones at k = 2, 3 and 6.
For spurious correlations, the planted spike is the test case: at $\rho = 0.9$ the model learns it and every map
marks it. At $\rho = 0$, where the model reacts only weakly (0.13–0.15 logits against 5.7–7.8), IG, Input × Gradient,
occlusion and Grad-CAM-1D already over-mark it 1.3–4.2 times, so a highlighted artefact alone does not show how much
the model uses it.

**Domain insights.** The global explanation (\cref{fig:global}) says what this model reads: mostly the limb leads and
the QRS complex, the T wave for ST/T changes, V1 for conduction disease and V5 for hypertrophy. That is consistent
with V1 being where bundle-branch QRS morphology is read and with V5 in the voltage criteria for hypertrophy, but the
limb group leads partly because it holds two independent leads, and for HYP the top unit changed between development
and fold 10. The local cases (\cref{fig:local}) show the limit of the maps: they agree at best on where to look, not on why.
The EBM, read directly from its terms (\cref{fig:global}c–d; exploratory), points to the same places in clinical
units. Its largest terms are the R′ amplitude in V1 for CD, the Q-wave duration in aVF and the R amplitude in V2 for
MI, the R amplitude in V5 for HYP and T-wave amplitudes in V4–V6 for STTC. Its CD term rises to +2.6 once the R′ wave
in V1 reaches 0.17 mV, and its MI term to about +1.3 once the Q wave in aVF lasts 36 ms, consistent with an R′ in V1
as the mark of a right bundle branch pattern and with the duration used for pathological Q waves. For the record of
\cref{fig:local}a, where the CNN's maps could only point at the limb group, the EBM names the evidence: a 58 ms Q
wave in aVF and Q waves in III and aVF, an inferior pattern. The CNN's importances say where; the EBM says what, on
features from a pipeline this audit did not check.
Part of the ST shift for women is already in the signal. For a cardiologist, the advice is to use the global profile
as a list of the lead groups and waves whose removal hurts the model most; to read the limb leads on the
ECG itself, since the limb row of a map pools six leads that carry two independent signals and cannot say which one
mattered; and not to read a difference between women's and men's maps as evidence that the model uses different
features without a control such as the input map.

**Deployment.** The EBM reaches a comparable observed macro AUROC (equivalence not tested) and explains itself in
measured ECG features [@rudin2019stop]. Temperature scaling, one temperature per class fitted on val_a, lowers the
expected calibration error (15 equal-width bins, mean over classes) from 0.028 to 0.023 (P8.6 holds); the Brier score
after scaling is 0.081 (the value before was not stored). Conformal risk control [@angelopoulos2024crc], calibrated
on val_b for a recall of 0.9, reaches 0.909 (P8.5 holds) with 1.83 labels per record for women and men alike. It
guarantees the expected recall marginally, over records exchangeable with the calibration set; it promises nothing
for a given sex or a given record.

**Fairness and robustness.** The model separates classes less well for women than for men (macro AUROC 0.917 against
0.936 for R1 s0); the TPR gap, the largest absolute female − male difference in true-positive rate over the five classes, is
0.06–0.10 over seeds. Reweighting by sex and age (R6) widened the gap in all three seeds (pooled relative reduction
$-45$ %, CI $-93$ % to $+12$ %; P8.3 fails). A
ThresholdOptimizer with equal true-positive rates, fitted on val_a where there was no AUROC gap, halved the gap for
one seed and widened it for two; thresholds per group fitted on about 500 records per sex should not be deployed
without validation on independent data. The conformal guarantee is marginal (exploratory): the same set size buys a
recall of 0.893 (CI 0.872 to 0.910) for women and 0.924 (0.908 to 0.938) for men, a difference of $-0.031$ (CI
$-0.054$ to $-0.007$). Noise augmentation (R7) did not
change AUROC on records annotated as noisy (pooled $+0.000$, CI $-0.004$ to $0.005$; P8.4 fails).

| Intervention | Metric | Before | After (95 % CI) | Verdict |
|----------------------------------|----------------------|--------------|----------------------------------------|------------------------|
| 8 independent leads instead of 12 | macro AUROC | 0.927 | 0.922 ($-0.005$; $-0.009$ to $-0.002$) | P8.2 fails |
| XAI three-lead set vs random three | macro AUROC | 0.896–0.897 | 0.917 ($+0.020$; 0.013 to 0.028) | P8.1 holds at k = 3 only |
| Sex × age reweighting (R6) | TPR gap F − M | 0.083 (s0) | 0.104 (s0); pooled $-45$ % | P8.3 fails |
| ThresholdOptimizer | TPR gap F − M | 0.083 (s0) | 0.095 (s0); 1 of 3 seeds halves it | P8.3 fails |
| Noise augmentation (R7) | AUROC, noisy records | 0.921 (s0) | 0.923 (s0); pooled $+0.000$ | P8.4 fails |
| Temperature scaling | ECE | 0.028 | 0.023 | P8.6 holds |
| Conformal risk control | recall | target 0.9 | 0.909; women 0.893 (0.872 to 0.910) | P8.5 holds overall |

Table: Actions on fold 10. \label{tab:actions}

# Discussion

**The thesis, with its qualifiers.** With this pre-registered battery and these sample sizes, no explanation
configuration meets all the criteria for a cardiologist to trust it as it is. For IG and occlusion that is a failed
test; for Saliency and SmoothGrad it reflects inconclusive randomisation checks and an artefact control that could
not be evaluated, not a demonstrated failure. Part of this is a limit of the methods and part a limit of the
protocol. It is not a verdict that the methods are useless: on fold 10 Saliency and SmoothGrad are faithful and stable, IG puts more
relevance in the clinical masks than random maps do, and the IG lead ranking reproduces the clinical lead sets.

**An explanation lottery.** Nine claims changed between development and fold 10; \cref{tab:changes} lists six,
and the other three (AUROC by sex, EBM against CNN, the top permutation unit for HYP) appear above. Four are
results on the explanation probe sets, computed with the same code: which methods are faithful swapped completely,
IG-zero passed completeness on one run, and one more subclass became "plausible" for the random map. The other five
are population results on val_a against fold 10, where val_a was also used for selection, so part of those changes
is selection optimism; the probe sets also doubled (125 to 250 records). Still, a single development run would have
told a confident and different story. Pre-registration is what made the instability visible: the criteria could not
move, so the results had to.

| Claim | Development | Fold 10 |
|----------------------------------------|----------------------------------------|------------------------------------------------|
| Faithful methods (same code) | occlusion, IG-NORM-beat | Saliency, SmoothGrad |
| Grad-CAM-1D faithfulness | partially | not faithful |
| IG-zero completeness on R1 s0 | fail | pass |
| Random map "plausible" | CLBBB, IMI, LAFB | CLBBB, CRBBB, IMI, LAFB |
| XAI lead subset beats random | at no k | at k = 3 (= clinical set) |
| 8 vs 12 leads equivalent | yes ($-0.002$) | no ($-0.005$) |

Table: Claims that changed between development (probe_val / val_a) and fold 10. \label{tab:changes}

**The controls needed controlling.** R4 did not fit its shuffled labels and R4b changed four verdicts (Sanity
checks); the $\rho = 0$ artefact model reacts to the spike without any change in AUROC (Salience vs reliance). With
0.2 logit instead of 0.1 (exploratory; the pre-registered verdict stands), the artefact control would be valid in both
seeds, and P7.2 would flag all three IG variants, Input × Gradient, occlusion and Grad-CAM-1D, with Saliency and
SmoothGrad inconclusive because the seeds disagree. Bounds calibrated on a null model, for P7.1 as for P4.1, would
have settled this in advance.

**How a cardiologist could misread these maps.** A bright limb row stands for two independent leads and the four derived from them,
not for aVL or any other single lead, and for contribution maps it is bright partly because it adds six traces. A map that sits on the QRS for a left bundle branch block looks
right, but the edge detector, which knows nothing about the model, localises almost as well: plausible is not
faithful. A reader who already suspects a diagnosis may find it in a map that highlights most of the beat; confirmation bias
is a risk this audit could not measure without a user study. And a stable map is not a faithful one: Saliency is the most stable
method across seeds and still keeps a rank correlation of 0.27 with a fully random network.

**Reproducibility and limitations.** A few Saliency and Input × Gradient maps missed the CPU–GPU tolerance on
development data, without changing any metric or flag. PTB-XL comes from one archive (PTB, Berlin, 1989–1996),
recorded at several sites on a few Schiller device models, so nothing here says how the model or its maps behave
elsewhere. P3.2 validates a replacement strategy with the same methods it then judges, which is circular. Grad-CAM-1D
has no lead resolution, which puts it at a disadvantage under deletion by lead-group × time chunks. The battery and
the global importances ran on R1 seed 0, the latter without patient CIs; stability across seeds is measured (P5.2),
but the battery was not repeated on other seeds. Robustness
was tested at one noise level. The probe sets are small, one LAFB code meets a combined LAFB/LPFB output, wave
segments come from an algorithm rather than from cardiologists, and the audit tests the maps, not how people read
them.

**What clinical use would need, and future work.** Explanations that pass weight randomisation; an artefact control
calibrated on a null model; probe sets large enough that labels stop moving; conformal sets calibrated within each
sex (Mondrian conformal prediction [@vovk2022alrw]); a fuller audit of the EBM, including its feature extractor; and a
user study showing that cardiologists decide better with the maps than without. Until then the defensible outputs of
this pipeline are the calibrated prediction sets, an interpretable model with comparable discrimination, and global
importance measured by intervention.

\nocite{pollard2026physionet}
