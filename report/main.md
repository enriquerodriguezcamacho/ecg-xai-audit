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
computing the first one (\cref{fig:summary}). Perturbations respect ECG physics; a planted artefact measures
reliance by intervention rather than by attribution [@lapuschkin2019cleverhans]; and the explanations drive actions,
each with a before/after number. With this battery and these sample sizes, none of the explanations meets the
criteria for a cardiologist to trust it as it is, while the model is accurate, well calibrated, and matched by an
interpretable alternative.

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
per superdiagnostic class (NORM, MI, STTC, CD, HYP). The main metric is the macro AUROC, as in the benchmark; F1 at
thresholds chosen on val_a is reported next to it. I drop the 411 records without a superclass. Each lead is
z-scored with statistics from the training folds; models train on random 2.5 s crops and every evaluation and
explanation uses the full 10 s record. Folds and probe sets are those of \cref{fig:summary}a; the probe sets hold 25
records per abnormal class plus 25 NORM-only records from val_a (development) and 50 + 50 from fold 10, drawn before
any explanation existed. A second model predicts the subclasses that localisation needs (AMI, IMI, LAFB, CLBBB,
CRBBB, LVH).

**Models.** The main model is resnet1d_wang [@wang2017resnet; @strodthoff2021benchmark] with five seeds (R1);
xresnet1d50 [@he2019bagoftricks] is the second architecture (R3) and a subclass model (R2) serves localisation. I
re-implemented both from the papers and trained them with AdamW, one-cycle scheduling and early stopping on the
val_a macro AUROC. Control and intervention runs: R4 (shuffled labels), R4b (shuffled labels, trained to memorise),
R5 (lead subsets), R6 (sex × age reweighting), R7 (electrode-level noise augmentation) and R9 (planted artefact). The
glass-box baselines are a prevalence model, a logistic regression on age and sex, an elastic-net logistic regression
on Uni-G features and an explainable boosting machine (EBM) [@nori2019interpretml].

**Physically consistent perturbations.** III, aVR, aVL and aVF are linear combinations of I and II
[@wagner2024explaining]. Editing one limb lead alone produces an ECG that cannot exist, so every perturbation edits
the eight independent leads and regenerates the rest, and noise is generated at electrode level. Removed signal is
replaced by zero, the training mean, linear interpolation or the same samples of a real NORM record (infill).

**Explanations.** \cref{tab:methods} lists the techniques and why each fits a 12-lead ECG. Local maps explain the
logit of one (record, class) pair. A random map, the input itself and an edge detector are controls: they appear in
every table and get no label. The default IG baseline was chosen on development data by a rule fixed in advance:
keep baselines that pass completeness, take the best faithfulness score.

| Technique | Scope | Why it fits a 12-lead ECG | What limits its reading |
|----------------------------------|--------------|--------------------------------------------|------------------------------------|
| Saliency [@simonyan2014saliency], SmoothGrad [@smilkov2017smoothgrad] | local | cheap, per sample and lead; SmoothGrad averages gradients over copies with electrode-level noise | a sensitivity, not a contribution |
| Input × Gradient [@shrikumar2016ixg] | local | a signed contribution in logit units that can be summed over a lead group | follows signal amplitude |
| Integrated Gradients [@sundararajan2017ig]: zero, low-pass (0.5 Hz), median NORM beat | local | contributions add up to the logit change from a baseline; two baselines are built from ECG signal (the record's drift; a median NORM beat at its R peaks) | depends on the baseline; may not converge |
| Occlusion [@zeiler2014occlusion], 200 ms windows × lead group | local | removes chunks the way the perturbations do, through the eight independent leads | coarse; depends on the replacement |
| Grad-CAM-1D [@selvaraju2017gradcam] | local | time profile of the last convolutional block | no lead resolution |
| Grouped permutation importance | global | permutes whole lead groups across records; model-agnostic | groups differ in size (limb holds two independent leads) |
| Wave ablation | global | removes one ECGDeli wave from every beat, the unit a cardiologist reads | depends on delineation and replacement |
| EBM on Uni-G features | transparent model | additive terms on measured ECG features | the features come from a pipeline not audited here |

Table: Explanation techniques. \label{tab:methods}

**Evaluation.** Each check has a pre-registered threshold and a patient-level bootstrap where it applies
[@hedstrom2023quantus]. Randomisation [@adebayo2018sanity]: maps should change when weights are re-initialised from
the top down (MPRT, P2.1), when the model is trained on shuffled labels (P2.2), and when another class is explained
(P2.3). Faithfulness [@petsiuk2018rise; @hooker2019roar]: deletion and insertion curves over lead-group chunks of
100 ms against ten random orderings (P3.1); a replacement strategy counts only if some method is faithful under it
(P3.2); IG completeness (P3.6). Robustness to electrode noise (P4.1) and amplitude tracking (P4.2); agreement between
methods, seeds and architectures (P5); localisation of subclass maps in clinical lead-group × wave masks (P6), which
measures plausibility, not faithfulness. A fixed rule turns the verdicts into one label per method (P9):
trustworthy (within this audit), use with caution, or not trustworthy.

**Salience vs reliance.** A one-sample 1.5 mV spike is added at the left-leg electrode 40 ms before each R peak in part
of the training records, correlated with the CD label with strength $\rho \in \{0, 0.5, 0.9\}$ (R9, two seeds each).
On the same probe records with and without the spike I measure how much attribution falls on it (coverage ratio, CR)
and how much the model reacts ($\Delta$logit). The control is valid if the $\rho = 0$ model ignores the spike and the
$\rho = 0.9$ model uses it (P7.1); a method is flagged if it marks a spike the model ignores (P7.2).

**Compute, software and use of AI.** Training ran on Kaggle GPUs; explanations, the battery and the frozen evaluation
on one DGX GPU with deterministic kernels, checked against a CPU run with tolerances fixed in advance. Software:
Python 3.12, PyTorch 2.15.0 (2.14.1 on the DGX), Captum 0.9.0 [@kokhlikyan2020captum] for Saliency, Input × Gradient, IG
and Grad-CAM-1D (SmoothGrad and occlusion are my own), MAPIE 1.6.0, fairlearn 0.15.0, interpret-core 0.7.8,
scikit-learn 1.9.1, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1, wfdb 4.3.1 and matplotlib 3.11.2. I wrote the code with
Claude Code, a generative AI assistant, under versioned guards (hooks that keep fold 10 closed and the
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
five-seed CNN mean is $+0.004$ (CI $-0.0004$ to $0.008$, exploratory): in macro AUROC the EBM matches the CNN. Its own
explanations were not audited here. The shuffled-label controls are at chance (R4 0.536, R4b 0.498).

| Model | Train | val_a | Fold 10 (95 % CI) |
|--------------------------------------------|----------------------|--------------|----------------------------------|
| R1 resnet1d_wang, mean of seeds 0–4 | 0.961 (seeds 0.956–0.971) | 0.936 | 0.927 (seeds 0.927–0.928) |
| R3 xresnet1d50, seeds 0–2 | | | 0.928–0.931 |
| EBM on Uni-G features | | | 0.931 (0.924–0.938) |
| Elastic-net LR on Uni-G features | | | 0.913 (0.904–0.921) |
| LR on age and sex / prevalence | | | 0.687 / 0.500 |

Table: Macro AUROC. \label{tab:t1}

## The trust scorecard

No method reaches "trustworthy" or even "use with caution" (\cref{tab:t2}). None passes weight randomisation (P2.1
fails for IG and occlusion and is inconclusive for the rest), and with the artefact control not evaluable (below) no
method could reach "trustworthy" in any case. "Use with caution" needs a pass on P2.1 or on label randomisation
(P2.2) together with at least partial faithfulness. Grad-CAM-1D is the only method that passes P2.2, against R4 only,
and it is not faithful under any replacement strategy. Saliency and SmoothGrad are the only faithful methods, and
neither randomisation check gives them a pass. Every method is "robust" by P4.1.

| Method | P2.1 | P2.2 | P3.3 | P3.6 (R1 s0) | P5.2 | Label |
|----------------------|------------|------------|----------------|----------------|--------------|----------------------|
| Saliency | inconcl. | inconcl. | faithful | n/a | stable | not trustworthy |
| SmoothGrad | inconcl. | inconcl. | faithful | n/a | stable | not trustworthy |
| Input × Gradient | inconcl. | inconcl. | partially | n/a | not stable | not trustworthy |
| IG-zero | fail | inconcl. | partially | pass | not stable | not trustworthy |
| IG-low-pass | fail | fail | partially | pass | stable | not trustworthy |
| IG-NORM-beat | fail | inconcl. | partially | pass | not stable | not trustworthy |
| Occlusion | fail | fail | partially | n/a | stable | not trustworthy |
| Grad-CAM-1D | inconcl. | pass | not faithful | n/a | not stable | not trustworthy |

Table: Trust scorecard on fold 10 (R1 s0; P4.1 "robust" and P7.2 "inconclusive" for every method). \label{tab:t2}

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

## Local explanations: one case

The case in \cref{fig:local}a was picked by a fixed rule: among the 50 MI probe records, the one with the highest MI
probability (0.9995) among those the model calls MI, so it is an easy case. In the full record lead I is upright,
lead II is small, noisy and mostly negative, III and aVF are deeply negative, and V1–V2 show rS complexes with the
transition around V3–V4. IG-low-pass and occlusion put 42 % and 58 % of their
relevance on the limb group and about 18 % on V2. IG concentrates on the QRS (56 %), Saliency spreads over P, ST
and T (QRS 18 %), and Grad-CAM-1D marks the QRS times in every lead group alike, because it has no lead resolution. The edge control,
which knows nothing about the model, also puts 68 % on the QRS and 20 % on V2; only the limb emphasis exceeds it.
A cardiologist would read the limb emphasis as "look at the inferior leads", where the small negative QRS in II is
what a reader would check for inferior Q waves (the same pattern also fits a left axis deviation). But the limb row
holds two independent leads and six derived traces, so the map cannot say
whether II, III and aVF or I and aVL drove the score, and the weight on V2 falls on an rS complex that is not
diagnostic by itself. The maps agree on where to look, not on why. Panel b shows attribution at its best, when the
evidence is a single point: the spike lifts the CD logit of the $\rho = 0.9$ model from $-2.9$ to 2.0, and IG-low-pass
puts its largest limb-group values on the spike samples.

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
most for CD (0.10) and V5 for HYP (0.07). These are one-seed importances without patient CIs.

![Global explanation on fold 10 (R1 s0, 2 158 records). (a) Drop in AUROC when one lead group is permuted across
records (mean of 10 repeats). (b) Drop in AUROC when one wave is removed from every beat by linear interpolation.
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
and fold 10. The local case (\cref{fig:local}a) shows the limit of the maps: they agree on where to look, not on why.
Part of the ST shift for women is already in the signal. For a cardiologist, the advice is to use the global profile
as a list of the lead groups and waves whose removal hurts the model most (one seed); to read the limb leads on the
ECG itself, since the limb row of a map pools six leads that carry two independent signals and cannot say which one
mattered; and not to read a difference between women's and men's maps as evidence that the model uses different
features without a control such as the input map.

**Deployment.** The EBM matches the CNN in macro AUROC [@rudin2019stop], and its feature terms are the natural next
object to audit. Temperature scaling, fitted on val_a, lowers the expected calibration error from 0.028 to 0.023
(P8.6 holds). Conformal risk control [@angelopoulos2024crc], calibrated on val_b for a recall of 0.9, reaches 0.909
(P8.5 holds) with 1.83 labels per record for women and men alike, although recall is lower for women (see Fairness
and robustness).

**Fairness and robustness.** The model separates classes less well for women than for men (macro AUROC 0.917 against
0.936 for R1 s0); the largest female-male gap in true-positive rate is 0.06–0.10 over seeds. Reweighting by sex and
age (R6) widened the gap in all three seeds (pooled change $-45$ %, CI $-93$ % to $+12$ %; P8.3 fails). A
ThresholdOptimizer with equal true-positive rates, fitted on val_a where there was no AUROC gap, halved the gap for
one seed and widened it for two; thresholds per group fitted on about 500 records per sex should not be deployed
without validation on independent data. The conformal guarantee is marginal (exploratory): the same set size buys a
recall of 0.893 (CI 0.872 to 0.910) for women and 0.924 (0.908 to 0.938) for men. Noise augmentation (R7) did not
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

**The thesis, with its qualifiers.** With this pre-registered battery and these sample sizes, none of the eight
explanation configurations meets the criteria for a cardiologist to trust it as it is. None passes weight
randomisation, and the control that should show whether they track reliance could not be evaluated. That is not a
verdict that the methods are useless: on fold 10 Saliency and SmoothGrad are faithful and stable, IG puts more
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

**The controls needed controlling.** R4 did not fit its shuffled labels, so a P2.2 pass against it was nearly free;
R4b changed four verdicts. The $\rho = 0$ artefact model reacts to the spike by 0.13–0.15 logits without any change in
AUROC: the 0.1 bound was strict for an out-of-distribution artefact, and a bound calibrated on a null model might have
made P7 decisive. The robustness bound is passed by every method and control, and the localisation metric favours
the limb group by construction; both are reported as pre-registered, with exploratory corrections next to them.

**How a cardiologist could misread these maps.** A bright limb row stands for two independent leads and the four derived from them,
not for aVL or any other single lead, and for contribution maps it is bright partly because it adds six traces. A map that sits on the QRS for a left bundle branch block looks
right, but the edge detector, which knows nothing about the model, localises almost as well: plausible is not
faithful. A reader who already suspects a diagnosis may find it in a map that highlights most of the beat; confirmation bias
is a risk this audit could not measure without a user study. And a stable map is not a faithful one: Saliency is the most stable
method across seeds and still keeps a rank correlation of 0.27 with a fully random network.

**Reproducibility and limitations.** A few Saliency and Input × Gradient maps missed the CPU-GPU tolerance on
development data, without changing any metric or flag. One dataset, one centre and one device family; small probe sets; one LAFB
code against a combined LAFB/LPFB output; wave segments from an algorithm, not from cardiologists. The audit tests
the maps, not how people read them.

**What clinical use would need, and future work.** Explanations that pass weight randomisation; an artefact control
calibrated on a null model; probe sets large enough that labels stop moving; conformal sets calibrated within each
sex (Mondrian conformal prediction [@vovk2022alrw]); an audit of the EBM's terms and of its feature extractor; and a
user study showing that cardiologists decide better with the maps than without. Until then the defensible outputs of
this pipeline are the calibrated prediction sets, an interpretable model that is as accurate, and global importance
measured by intervention.

\nocite{pollard2026physionet}
