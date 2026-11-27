<!--
Report (M15). Markdown + pandoc + xelatex (D-025), max 8 pages. Final version: numbers from results/final, the
fold-10 probe-set batteries and the exploratory post-hoc tables (D-044-D-047), checked by
scripts/check_report_numbers.py; development numbers are named as such in the sentence.
Attributions are discussed at lead-group level (limb, V1-V6), never for a single limb lead.
-->

# Introduction

A deep 12-lead ECG classifier reaches a macro AUROC of about 0.93 on PTB-XL [@strodthoff2021benchmark], and the heatmaps
that come with its predictions look convincing. A heatmap, though, is a claim about the model: that the highlighted
leads and waves drove the output. A cardiologist sees it next to a suggested diagnosis and has to judge whether it
supports or contradicts it; a manufacturer may cite it as evidence of transparency and human oversight under the EU
Medical Device Regulation and, for a high-risk system, the AI Act. Neither can tell from the picture alone whether it
shows what the model uses or only what looks clinically plausible.

This report asks whether a cardiologist can trust those explanations, and answers it for one concrete model. I
trained a 1D ResNet on PTB-XL, explained its predictions with six common attribution methods (eight
configurations, since Integrated Gradients runs with three baselines), and tested the
explanations against criteria I pre-registered before computing the first one. The audit combines four things: a
pre-registered battery that ends in a trust label per method; perturbations that respect ECG physics, so that no
test feeds the model an impossible signal; a control in which I plant an artefact with known strength and measure
reliance by intervention rather than by attribution [@lapuschkin2019cleverhans]; and actions driven by the
explanations (fewer leads, fairness, noise, calibrated prediction sets), each with a before/after number. The short
answer, with this battery and these sample sizes, is that none of the explanations meets the criteria for a
cardiologist to trust it as it is, while the model itself is accurate, well calibrated, and matched by an
interpretable alternative.

![The audit pipeline; every criterion was fixed before the first explanation. \label{fig:pipeline}](F0_pipeline.pdf){width=92%}

# Data and Methods

**Data.** PTB-XL 1.0.3 [@wagner2022ptbxl; @wagner2020ptbxl] has 21 799 ten-second 12-lead ECGs from 18 869 patients.
I use the 100 Hz version and the five superdiagnostic classes (NORM, MI, STTC, CD, HYP) as a multi-label task, and
drop the 411 records without a superclass. A second model predicts the diagnostic subclasses that localisation
needs (AMI, IMI, LAFB, CLBBB, CRBBB, LVH). PTB-XL+ 1.0.1 [@strodthoff2023ptbxlplus_data; @strodthoff2023ptbxlplus]
supplies the Uni-G features of the glass-box baselines and the ECGDeli fiducials that cut each beat into six wave
segments (P, PR, QRS, ST, T, TP). Folds 1-8 train the models. Fold 9 is split by patient into val_a (model selection,
thresholds, temperature, every explanation choice) and val_b (conformal calibration only). Fold 10 is the test set
and is used once. Explanations run on probe sets drawn before any explanation existed: 25 positives per abnormal
class plus 25 NORM-only records from val_a for development, and 50 + 50 from fold 10 for the final numbers.

**Models.** The main model is resnet1d_wang [@wang2017resnet; @strodthoff2021benchmark] with five seeds (R1);
xresnet1d50 [@he2019bagoftricks] is the second architecture (R3) and a subclass model (R2) serves localisation. I
re-implemented both from the papers and trained them with AdamW, one-cycle scheduling and early stopping on val_a,
on random 2.5 s crops; explanations use the full 10 s record. Control and intervention runs are R4 (shuffled labels),
R4b (shuffled labels, trained to memorise, D-031), R5 (lead subsets), R6 (sex x age reweighting), R7 (electrode-level
noise augmentation), R8 (band-pass) and R9 (planted artefact). The glass-box baselines are a prevalence model, a
logistic regression on age and sex, an elastic-net logistic regression on Uni-G features and an EBM
[@nori2019interpretml].

**Physically consistent perturbations.** III, aVR, aVL and aVF are linear combinations of I and II
[@wagner2024explaining]. Editing one limb lead alone produces an ECG that cannot exist, so every perturbation edits the
eight independent leads (I, II, V1-V6) and regenerates the rest; noise is generated at electrode level. Attributions are compared on seven lead groups (limb, V1, ..., V6) over time and on the 7 x 6
lead-group x wave cells. Removed signal is replaced by zero, the train mean, linear interpolation or the same samples
of a real NORM donor (infill).

**Explanations.** Saliency [@simonyan2014saliency], SmoothGrad [@smilkov2017smoothgrad], Input x Gradient
[@shrikumar2016ixg], Integrated Gradients (IG) [@sundararajan2017ig] with three baselines (zero, the record low-pass
filtered at 0.5 Hz, and a median NORM beat placed at the record's R peaks), occlusion [@zeiler2014occlusion] and
Grad-CAM-1D [@selvaraju2017gradcam] explain logits for one (record, class) pair. A random map, the input itself and
an edge detector are controls: they appear in every table and get no label. The default IG baseline was chosen by a
rule fixed before any result (D-030): drop strategies that share a reference signal with a baseline, keep baselines
that pass the completeness criterion, take the best faithfulness score.

**Evaluation.** Each check has a pre-registered threshold and a patient-level bootstrap where it applies.
Randomisation [@adebayo2018sanity]: maps should change when weights are re-initialised from the top down (MPRT,
P2.1), when the model is trained on shuffled labels (P2.2), and when another class is explained (P2.3).
Faithfulness [@petsiuk2018rise; @hooker2019roar]: deletion and insertion curves over lead-group chunks of 100 ms,
against a floor of ten random orderings (P3.1); a replacement strategy counts only if some method is faithful under
it (P3.2); IG completeness (P3.6). Robustness to electrode noise (P4.1) and amplitude tracking (P4.2); agreement
between methods, seeds and architectures (P5); localisation of subclass maps in clinical lead-group x wave masks (P6),
which measures plausibility, not faithfulness. A fixed rule turns the verdicts into one label per method:
trustworthy (within this audit), use with caution, or not trustworthy (P9).

**Salience vs reliance.** A one-sample 1.5 mV spike is added at the left-leg electrode 40 ms before each R peak in
part of the training records, correlated with the CD label with strength $\rho \in \{0, 0.5, 0.9\}$ (R9, two seeds
each). On the same probe records with and without the spike I measure how much attribution falls on it (coverage
ratio, CR) and how much the model reacts to it ($\Delta$logit, and the CD AUROC change on val_a). The intervention is
the ground truth. The control is valid if the $\rho = 0$ model ignores the spike and the $\rho = 0.9$ model uses it
(P7.1); a method is flagged if it highlights a spike the model ignores (P7.2) and tracks reliance if CR follows
$\rho$ and $|\Delta\mathrm{logit}|$ (P7.3). The two seeds combine conjunctively (D-036).

**Compute.** Training ran on Kaggle GPUs; explanations, the battery and the frozen evaluation on one DGX GPU with
deterministic kernels (D-037, D-043), checked against a CPU computation with tolerances fixed in advance (D-035).

| Topic | Decision | Results seen? |
|----------|-------------------------------------------------------|-----------|
| Compute | CPU grid by role (D-007-D-009); Kaggle training (D-020-D-029); DGX for XAI and the final run (D-035, D-043) | timings only |
| Targets and probes | LAFB = SCP code LAFB, combined LAFB/LPFB output (D-016); probe sizes (D-017) | no |
| Battery rules | P9 label rules (D-021); deletion AND insertion, P2.1 "inconclusive" (D-023); IG baseline rule (D-030, D-032) | no |
| GPU numerics | TF32 off, deterministic kernels, torch 2.14.1 on the DGX (D-037) | no |
| Label control | R4 does not fit its labels; exploratory R4b that does (D-031) | R4 training only |
| Seed pooling | P8.3 / P8.4 seed mean + pooled CI (D-033); P7 conjunctive (D-036) | D-033: yes, all per-seed negative |
| Added before fold 10 | random logit after the unlock (D-038); P4.1 and infill (D-039); ThresholdOptimizer, noise subsets (D-041) | no |
| Exploratory analyses | CPU-vs-GPU detail (D-042); localisation vs random maps (D-044); robustness vs the input control (D-045); EBM vs CNN (D-046); conformal recall by sex (D-047) | yes; none replaces a verdict |

Table: Deviations from the pre-registered plan (full log: docs/decisions.md). No threshold or mask was changed.
\label{tab:deviations}

# Results

All numbers come from fold 10 (2 158 records, 1 877 patients; explanations on 250 probe records and 180 subclass
records) unless a sentence says development. Confidence intervals are patient-level bootstrap 95 % intervals.

## The model and its baselines

The main model matches the published benchmark: macro AUROC 0.927 averaged over five seeds, 0.927 for seeds 0-2,
inside the 0.921-0.930 reference (P1.2 holds; \cref{tab:t1}). The second architecture is no better (0.928-0.931).
The EBM on Uni-G features reaches 0.931. Paired on the same patients, the EBM minus the five-seed CNN mean is
$+0.004$ (CI $-0.0004$ to $0.008$; exploratory, D-046): in macro AUROC the EBM matches the CNN, and the deep model
buys no measurable discrimination. The EBM is not transparent end to end, since it sits on a feature extractor, and
its own explanations were not audited here, but the case for the CNN has to rest on something other than AUROC. The shuffled-label controls are at chance (R4 0.536, R4b 0.498).

| Model | Macro AUROC, fold 10 (95 % CI) |
|---|---|
| R1 resnet1d_wang, seeds 0-4 | 0.927-0.928 (mean 0.927) |
| R3 xresnet1d50, seeds 0-2 | 0.928-0.931 |
| EBM on Uni-G features | 0.931 (0.924-0.938) |
| Elastic-net LR on Uni-G features | 0.913 (0.904-0.921) |
| LR on age and sex / prevalence | 0.687 / 0.500 |

Table: Discrimination on fold 10. \label{tab:t1}

## The trust scorecard and where each method falls

No method reaches "trustworthy" or even "use with caution" (\cref{tab:t2}). No method passes weight randomisation
(P2.1 fails for IG and occlusion and is inconclusive for the rest), and with the artefact control not evaluable (P7,
below) no method could reach "trustworthy" in any case. "Use with caution" needs a pass on P2.1 or on label
randomisation (P2.2) together with at least partial faithfulness. Grad-CAM-1D is the only method that passes P2.2,
against R4 only, and it is not faithful under any replacement strategy. Saliency and SmoothGrad are the only
faithful methods, and neither randomisation check gives them a pass. Every method is "robust" by P4.1.

| Method | P2.1 | P2.2 | P3.3 | P3.6 (R1 s0) | P5.2 | Label |
|---|---|---|---|---|---|---|
| Saliency | inconcl. | inconcl. | faithful | n/a | stable | not trustworthy |
| SmoothGrad | inconcl. | inconcl. | faithful | n/a | stable | not trustworthy |
| Input x Gradient | inconcl. | inconcl. | partially | n/a | not stable | not trustworthy |
| IG-zero | fail | inconcl. | partially | pass | not stable | not trustworthy |
| IG-low-pass | fail | fail | partially | pass | stable | not trustworthy |
| IG-NORM-beat | fail | inconcl. | partially | pass | not stable | not trustworthy |
| Occlusion | fail | fail | partially | n/a | stable | not trustworthy |
| Grad-CAM-1D | inconcl. | pass | not faithful | n/a | not stable | not trustworthy |

Table: Trust scorecard on fold 10 (P9, R1 s0; P4.1 "robust" and P7.2 "inconclusive" for every method).
\label{tab:t2}

## Sanity checks

After every block of the network is re-initialised, the median Spearman correlation between the original and the
randomised maps is still 0.50-0.54 for IG, Input x Gradient and occlusion, and 0.27 for Saliency and SmoothGrad
(\cref{fig:sanity}). Grad-CAM-1D ends lowest (0.11; its curve is not monotone) but does not drop early enough to
pass. A substantial part of the ranking
of $|A|$ is shared with a fully randomised network, the failure Adebayo et al. described for images
[@adebayo2018sanity]. Explaining a random other class (P2.3) gives similarities of 0.56-0.70: the maps depend on the
class asked about, but not much.

Label randomisation needs a control that has learned noise. The pre-registered R4 barely fitted its shuffled labels
(train macro AUROC on them 0.555), so a P2.2 pass against it is weak evidence; R4b memorised them (0.982). Against
R4b the similarities move by $-0.07$ to $+0.06$ for most methods and four verdicts change: Grad-CAM-1D's pass becomes
inconclusive (its similarity rises from $0.01$ to 0.21, paired CI of the change 0.18-0.26), IG-zero and IG-NORM-beat
go from inconclusive to fail, and occlusion from fail to inconclusive. R4b also differs from R1 in input length,
regularisation, epochs and code version, so P2.2 is reported on R4, as pre-registered, with this caveat.

![Randomisation checks on fold 10: cascading MPRT, label randomisation against R4, random logit. Lower means the map
depends more on the parameters, labels or class. \label{fig:sanity}](F4_final.pdf){width=88%}

## Faithfulness and IG completeness

All four replacement strategies are informative on fold 10 (P3.2). Samples whose output barely moves when the whole
record is replaced ($|f(x) - f(b)| < 0.1$, SPEC §9) are excluded for every method and for the random floor, and
counted: 249, 246, 246 and 247 of 250 remain under zero, mean, interpolation and infill. Saliency and SmoothGrad are
faithful under all four; IG, Input x Gradient and occlusion only under some (partially); Grad-CAM-1D under none.

The default IG baseline was chosen on the development probe set by a rule fixed in advance (D-030): IG-zero had the
best faithfulness score there but failed completeness (P3.6), so the rule chose IG-low-pass, and the choice held with
the mean strategy alone. On both probe sets IG-zero fails P3.6 on R1 s3, R3 and R2; on fold 10 it passes on R1 s0,
and IG-low-pass joins the failures (14 and 15 of 250 samples above the bound on R1 s3, 53 and 45 on R3, 10 of 180
each on R2), while IG-NORM-beat passes everywhere (at most 8 of 250). On R1 the failing samples have a small logit
gap between input and baseline, where a relative criterion is ill-conditioned; on R3 they do not, which points to
plain non-convergence.

## Robustness, stability and agreement

Every method is "robust" by P4.1 (median average sensitivity below 0.5 at 5 % electrode noise), the controls
included, so the pre-registered bound does not separate methods at this noise level. Relative to the input-copy
control of the same model (D-045, exploratory), the maps change 2.1-3.2 times as much for occlusion, Grad-CAM-1D and
the IG variants, and 4.9-7.8 times as much for SmoothGrad, Input x Gradient and Saliency. This ranks Saliency as the
least robust, although it is the most stable across seeds, and the model-agnostic edge map already sits at 1.8, so
the ratio partly reflects how each map is built. The local Lipschitz estimate is not normalised by the scale of a map
and cannot rank methods. Amplitude tracking (P4.2) flags IG-zero
(median 0.63): its maps partly follow the signal's magnitude.

Across five seeds Saliency and SmoothGrad are the most stable (median Spearman 0.91 at lead-group x wave level;
$n = 1\,000$ seed pairs of records) and also across architectures (0.87). IG-low-pass (0.72) and occlusion (0.71) are
stable; IG-zero, IG-NORM-beat and Input x Gradient (0.67-0.69) and Grad-CAM-1D (0.64) are not, and Grad-CAM-1D barely
agrees across architectures (0.16). Methods agree only moderately with each other (mean Spearman 0.55, from 0.41 to
0.997 for Saliency against SmoothGrad), about as much as IG agrees with a model-agnostic edge map (0.51-0.62).

## Localisation

IG with any baseline puts more relevance inside the clinical lead-group x wave mask than a uniform map for all six
subclasses (coverage ratio CI above 1; 17.5-20.5 for LAFB; $n = 30$ per subclass). Yet the random control is
"plausible" for four subclasses and the edge detector for five. The metric explains it: for contribution maps a
lead group sums its leads, so the limb group adds six leads while each precordial group has one, and the uniform
reference does not account for that. P6 is reported as pre-registered, with this bias. Divided by random maps on the
same record with the same grouping (exploratory, D-044), IG-low-pass stays 1.8-9.7 times above random with CIs above
1 for every subclass, but the edge detector is also above random for five of six, and about as high as IG for AMI,
CLBBB and LVH (not for CRBBB, LAFB or IMI). The localisation survives the correction, yet for half of the subclasses a
map that only finds steep signal does as well. All of this is plausibility, not faithfulness.

## Salience vs reliance

The artefact control did not work as designed. At $\rho = 0.9$ the model relies heavily on the spike (median
$|\Delta\mathrm{logit}|$ 5.7 and 7.8 in the two seeds; CD AUROC 0.08-0.09 higher with the spike, on val_a). At
$\rho = 0$ the population CD AUROC does not move ($-0.001$ and $-0.002$), but the median $|\Delta\mathrm{logit}|$ on
the fold-10 probes is 0.13 and 0.15, above the pre-registered 0.1, so P7.1 fails in both seeds and P7.2 and P7.3 are
inconclusive for every method, as they already were on the development set. Descriptively, every method gives the
spike more relevance as $\rho$ grows, IG most steeply (up to 11 times its share at $\rho = 0.9$). IG, Input x
Gradient, occlusion and Grad-CAM-1D already give it 1.3-4.2 times its share at $\rho = 0$; Saliency is the only method
that does not over-mark it there (about 1). With P7 inconclusive, this is an observation and not a verdict.

# Actions and Insights

**Lead reduction.** The IG lead ranking (II, I, V2, V1, V3, V5, V4, V6, fixed on development data) recovers the
clinical sets: at k = 2 and 3 it picks exactly {I, II} and {I, II, V2}. Retrained on those leads (ROAR), the
three-lead set beats random three-lead subsets ($+0.020$, CI $0.013$ to $0.028$), so P8.1 holds at k = 3 only (one
of four sizes). There the XAI subset is the clinical one, and both random three-lead draws happened to contain no limb
lead, so the gain is mostly "limb leads beat no limb leads" (one seed, two random draws). At k = 1 and 2 the XAI
subsets do not beat random ones, and at k = 6 they are slightly worse ($-0.004$, CI $-0.007$ to $-0.001$). Without retraining (KAR, the missing leads replaced by their train mean), the
XAI-ranked subsets beat random ones at k = 2, 3 and 6 ($+0.05$, $+0.08$ and $+0.02$). Eight independent leads come
close to twelve but not within the pre-registered equivalence margin ($-0.005$, CI $-0.009$ to $-0.002$; P8.2 fails).
For a reduced-lead device the useful output is a ranking that agrees with clinical practice, not a new lead set.

**A glass-box model for the clinical user.** The EBM on Uni-G features matches the CNN in macro AUROC (0.931 against
0.927) and explains itself through feature terms rather than post-hoc maps that fail randomisation. Its terms and the
feature extractor were not audited here, so this is a recommendation to audit and test the EBM next, not a finished
answer; but for a clinical team that needs both accuracy and an explanation, it is the better starting point.

**Calibration and uncertainty.** Temperature scaling, fitted on val_a, lowers the expected calibration error from
0.028 to 0.023 and improves four of five classes (P8.6 holds). Conformal risk control [@angelopoulos2024crc],
calibrated on val_b for a recall of 0.9, reaches 0.909 on fold 10 (P8.5 holds) with 1.83 labels per record, the same
for women and men. The guarantee is marginal, though, and it does not hold within each sex (exploratory, D-047): the
same set size buys a recall of 0.893 (CI 0.872 to 0.910) for women and 0.924 (0.908 to 0.938) for men, a gap of
$-0.031$ (CI $-0.054$ to $-0.007$). The sets say how many diagnoses remain plausible for a record, which a clinician
can act on, but before deployment they need calibration by sex (Mondrian conformal) or a target that holds for
the worse-served group.

**Fairness.** On fold 10 the model separates classes less well for women than for men (macro AUROC 0.917 against
0.936 for R1 s0), and the largest female-male gap in true-positive rate over classes is 0.06-0.10. Both mitigations
failed out of sample. Reweighting the training data by sex and age (R6) widened the gap in all three seeds (pooled
change $-45$ %, CI $-93$ % to $+12$ %; P8.3 fails). A ThresholdOptimizer with equal true-positive rates across sexes,
fitted on val_a, halved the gap for one seed and widened it for the other two, at a small cost in macro F1 (0.746 to
0.730 for s0). The development set showed no AUROC gap between sexes, so the thresholds were fitted where no gap
existed, on about 500 records per sex and as few as 54 positives in a class; they did not transfer, and thresholds per
group should not be deployed without validation on independent data. The gap itself moves by 0.04 across R1 seeds,
about as much as R6 changed it.

**Noise.** Electrode-level noise augmentation (R7) did not change AUROC on the records annotated as noisy (pooled
$+0.000$, CI $-0.004$ to $0.005$; P8.4 fails), nor on baseline drift ($n = 231$) or static noise ($n = 307$).

**What the model uses.** By grouped permutation, the limb group carries most of the evidence for every class (AUROC
drop 0.13-0.19 for NORM, MI, STTC and CD, 0.09 for HYP). The limb group holds two independent leads against one per
precordial group, which explains part of that lead. Removing one wave at a time, the QRS complex matters most for
CD, MI and HYP and the T wave for STTC. For hypertrophy the two measures disagree: permutation puts the limb group first, while removing a single
lead-group x wave cell hurts most for the QRS in V5 (0.06, against 0.04 for the limb QRS), which matches the lateral
R-wave part of voltage criteria but not the V1 / V3 S waves. These are one-seed importances without patient CIs.

# Discussion

**The thesis, with its qualifiers.** With this pre-registered battery and these sample sizes, none of the eight
explanation configurations meets the criteria for a cardiologist to trust it as it is. None passes weight
randomisation, and the artefact control that should show whether they track reliance could not be evaluated. That is
not a verdict that the methods are useless. On fold 10 Saliency and SmoothGrad are faithful under all four
replacement strategies and stable across seeds (on the development set they were only partially faithful), IG puts
more relevance in the clinical masks than random maps do (plausibility, not faithfulness), and the IG lead ranking
reproduces the clinical lead sets.

**An explanation lottery.** Nine claims changed between development and fold 10 (\cref{tab:changes}). Four are
results on the explanation probe sets, computed with the same code on both (the development column uses the
final battery re-run on the development probes): which methods are faithful swapped completely, IG-zero passed
completeness on one run, and one more subclass became "plausible" for the random map. The other five are population
results on val_a against fold 10, where val_a was also used for selection, so part of those changes is selection
optimism. The probe sets also doubled (125 to 250 records, 15 to 30 per subclass), so some passes gain power. Even
so, a single development run would have produced a confident and different story. Pre-registration is what made the
instability visible: the criteria could not move, so the results had to.

| Claim | Development | Fold 10 |
|---|---|---|
| P3.3 faithful methods (same code) | occlusion, IG-NORM-beat | Saliency, SmoothGrad |
| Grad-CAM-1D faithfulness (P3.3) | partially | not faithful |
| P3.6 for IG-zero on R1 s0 | fail | pass |
| Random map "plausible" (P6) | CLBBB, IMI, LAFB | CLBBB, CRBBB, IMI, LAFB |
| XAI lead subset beats random (ROAR) | at no k | at k = 3 (= clinical set) |
| 8 vs 12 leads equivalent (P8.2) | yes ($-0.002$) | no ($-0.005$) |
| Largest PFI drop for HYP | V5 | limb group |
| AUROC women vs men (R1 s0) | 0.935 vs 0.935 | 0.917 vs 0.936 |
| EBM vs CNN | equal (0.936) | EBM $+0.004$ (CI includes 0) |

Table: Claims that changed between development (probe_val / val_a) and fold 10. \label{tab:changes}

The ThresholdOptimizer is a different case: it met P8.3 in all three seeds in-sample on val_a and in one of three on
fold 10, which is overfitting to the data it was fitted on rather than probe-set instability.

**The controls needed controlling.** Two pre-registered controls did not behave as designed. R4 did not fit its
shuffled labels, so a P2.2 pass against it was nearly free; R4b memorised its labels and changed four verdicts. The
$\rho = 0$ artefact model reacts to the spike by 0.13-0.15 logits without any change in AUROC, on both probe sets: a
spike in a position the model rarely sees moves its output a little. A bound of 0.1 logit was strict for an
out-of-distribution artefact, and a bound calibrated on a null model might have made P7 decisive; but a model that
moves by 0.13 does react to the spike, so attribution on it at $\rho = 0$ is not cleanly a false positive.

**What P4.1 and P6 can and cannot say.** The robustness bound is passed by every method and every control, so it
does not separate them; normalising by the input control does. The localisation metric favours the limb group by
construction. Both are reported as pre-registered, with exploratory corrections (D-044, D-045) next to them.

**Reproducibility.** Saliency and Input x Gradient maps did not reproduce between CPU and GPU at the pre-registered
$10^{-3}$ bound on the development set (6 of 44 maps; up to $6.9 \times 10^{-3}$). The differences sit in 2-7 samples
per map, the maps keep a Spearman correlation of at least 0.9997, and none of the 401 store-only metrics or flags
changed (D-042). I report it as a failure of the criterion, not of the conclusions.

**Deviations.** One change in \cref{tab:deviations} matters for interpretation: the seed pooling for the fairness and
noise interventions (D-033) was decided after the per-seed development results, all negative; it cannot turn them
positive, but it was not pre-registered. The analyses marked exploratory (D-042, D-044-D-047) were added after
development results and never replace a pre-registered verdict.

**Limitations.** One dataset, one centre and one device family; nothing here says how the model or its explanations
behave elsewhere. The probe sets are small, which is the point of the previous table. LAFB is a single SCP code while
the subclass model has one LAFB/LPFB output. Wave segments come from an algorithm, not from cardiologists. A
cardiologist could still misread a faithful, stable map as a reason; the audit tests the maps, not how people read
them.

**What clinical use would need.** Explanations that pass weight randomisation; an artefact control calibrated on a
null model, so that tracking of reliance can be tested; probe sets large enough that labels stop moving; and a user
study showing that cardiologists decide better with the maps than without. Until then the defensible outputs of this
pipeline are the calibrated prediction sets (once calibrated by sex), an interpretable model that is as accurate, and global importance
measured by intervention.

\nocite{pollard2026physionet}
