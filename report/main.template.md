<!--
Report (M15). Markdown + pandoc + xelatex (D-025), max 8 pages. Markers until the frozen evaluation is imported:
[DEV] = development number (val_a / probe_val, official GPU outputs), to be replaced by its fold-10 counterpart;
[FINAL] = a number that only the frozen evaluation (results/final) provides. Every [DEV] number in Results and
Actions is replaced or explicitly kept as a development number before submission (scripts/check_report_numbers.py).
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
explanations (fewer leads, fairness, noise, calibrated prediction sets), each with a before/after number.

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

Table: Deviations from the pre-registered plan (full log: docs/decisions.md). No threshold or mask was changed.
\label{tab:deviations}

# Results

Numbers marked [DEV] are development numbers (val_a, or the 125-record development probe set) from the official GPU
outputs; the final version replaces them with fold-10 numbers [FINAL].

## The model and its baselines

\Cref{tab:t1} shows that the main model is as good as the published benchmark: macro AUROC {{r1_mean}} averaged over five
seeds on val_a [DEV] (fold 10 {{t1_fold10}}, against a reference of 0.921-0.930). The second architecture is no better
({{r3_range}} [DEV]). The surprise is the EBM on Uni-G features, which matches the CNN at {{ebm}} [DEV] (overlapping
CIs; I ran no paired test). On this dataset the deep model shows no measurable gain in discrimination. The EBM is not
transparent end to end, since it sits on the Uni-G feature extractor, but the case for the deep model has to rest on
something other than AUROC.

| Model | Macro AUROC [DEV, val_a, n = 1 076] | Fold 10 |
|---|---|---|
| R1 resnet1d_wang, seeds 0-4 | 0.935-0.937 (mean 0.936) | {{t1_f_r1}} |
| R3 xresnet1d50, seeds 0-2 | 0.936-0.939 | {{t1_f_r3}} |
| EBM on Uni-G features | 0.936 (0.928-0.945) | {{t1_f_ebm}} |
| Elastic-net LR on Uni-G features | 0.917 (0.907-0.928) | {{t1_f_lr}} |
| LR on age and sex / prevalence | 0.680 / 0.500 | {{t1_f_lrage}} |

Table: Discrimination (patient-bootstrap 95 % CIs in brackets). \label{tab:t1}

## Sanity checks

No method passes cascading randomisation (P2.1) [DEV]. After every block of the network is re-initialised, the
median Spearman correlation between the original and the randomised maps is still {{mprt_ig}} for IG, Input x Gradient
and occlusion, and {{mprt_sal}} for Saliency and SmoothGrad (\cref{fig:sanity}). Only Grad-CAM-1D falls clearly ({{mprt_gc}}), but
not fast enough to pass. A substantial part of the ranking of $|A|$ is shared with a fully randomised network, the
failure Adebayo et al. described for images [@adebayo2018sanity].

The label-randomisation check (P2.2) needs a control that has learned noise, and the pre-registered R4 did not: its
train macro AUROC on its own shuffled labels was 0.555, so it is close to an untrained network. I trained R4b on full
records for 100 epochs without weight decay; it memorised its shuffled labels (train AUROC 0.982) [DEV]. Against R4b
the similarities move little for most methods {{p22_delta}} but four verdicts change. Grad-CAM-1D, the only
method that passed against R4 (similarity {{p22_gc_r4}}), rises to {{p22_gc_r4b}} (paired CI of the change {{p22_gc_ci}}) and becomes
inconclusive; IG-zero, IG-NORM-beat and Input x Gradient cross the 0.5 bound and fail. R4b also differs from R1 in
input length, regularisation, epochs and code version, so it cannot isolate the labels. The Input x Gradient flip
sits on the bound ({{p22_ixg}}), and the Grad-CAM-1D shift is in $|A|$ only. P2.2 is reported on R4, as pre-registered,
with this caveat. Explaining a random other class (P2.3) gives
similarities of {{p23}} for every method [DEV], between the pass and fail bounds: the maps depend on the class
asked about, but not by much.

![Randomisation checks [DEV]: cascading MPRT, label randomisation against R4, random logit. Lower means the map
depends more on the parameters, labels or class. \label{fig:sanity}]({{fig_sanity}}){width=88%}

## Faithfulness and the choice of IG baseline

Under mean replacement, deleting the highest-ranked lead-group chunks first hurts the model more than deleting random
chunks for every non-control method; under interpolation and zero replacement the deletion CI includes the random
floor for IG-zero, IG-low-pass and Input x Gradient [DEV]. All three strategies are informative (P3.2). Under the full
pre-registered rule (deletion and insertion, every informative strategy), Saliency, SmoothGrad, occlusion and
IG-NORM-beat are faithful; Grad-CAM-1D is partially faithful, and so is the edge-detector control; IG-zero,
IG-low-pass and Input x Gradient are not (P3.3) [DEV].
Samples whose output barely moves when the whole record is replaced ($|f(x) - f(b)| < 0.1$, SPEC §9) are excluded
for every method and for the random floor, and counted: {{p3n_dev}} (development, probe_val); on fold 10 {{p3n_final}}.

IG completeness (P3.6) decided the default baseline. On the four development runs, IG-zero fails on R1 s0, R2 and R3
(7/125, 5/90 and 22/125 samples above the bound; one sample over the 5 % allowance on R1 s0 and R2) and, across the
five R1 seeds, also on s3 (10/125); IG-low-pass fails on R3 (23/125); IG-NORM-beat passes everywhere {{dev_tag_p36}}. The failing samples have a small logit
gap between input and baseline (median 0.38 against 2.23 on R1 s0), where a relative error criterion is
ill-conditioned; the absolute completeness error of IG-zero is small (median 0.004 logit). On R1 s0 IG-zero has the
highest faithfulness score (4.42) but is ineligible, so the rule chose IG-low-pass (4.31; IG-NORM-beat 3.01), and the
same baseline wins with the mean strategy alone {{dev_tag_igsel}}. The chosen baseline then turns out not to be faithful under
P3.3, while the one with the lowest score is: the selection score averages heavy-tailed relative improvements, while
P3.3 asks for a CI above the floor under every strategy, and the two rank baselines differently.

## Robustness, stability and agreement

Robustness to small electrode noise (P4.1) was added before the final run (D-039). Every method is "robust" by the
pre-registered bound (median average sensitivity below 0.5), the controls included (development, probe_val); on fold
10 {{p41_final}}. The bound does not separate methods at 5 % noise. Relative to the input-copy control of the same model
and split (D-045, exploratory), the maps change {{p41x_dev_low}} times as much for occlusion, Grad-CAM-1D and the IG variants,
and {{p41x_dev_high}} times as much for SmoothGrad, Input x Gradient and Saliency (development, probe_val); on fold 10
{{p41x_final}}. The local Lipschitz estimate is not normalised by the scale of a map and cannot rank methods. Amplitude tracking (P4.2) flags IG-zero (median {{amp_igzero}}) [DEV]: its
maps partly follow the signal's magnitude, which is what a zero baseline invites.

Saliency and SmoothGrad are the most stable maps across five seeds of the same model (median Spearman {{p5_sal}} at
lead-group x wave level) and across architectures ({{p5_arch}}) [DEV]. IG-low-pass and occlusion are stable across
seeds ({{p5_lp_occ}}); IG-zero, IG-NORM-beat, Input x Gradient ({{p5_unstable}}) and Grad-CAM-1D ({{p5_gc}}) are not (P5.2, bound 0.7;
the IG-zero and IG-NORM-beat CIs straddle it), and Grad-CAM-1D barely agrees across architectures ({{p5_gc_arch}}). These seed
numbers compare s0 with s1-s4 ({{p5_n}}). Methods agree only moderately with each other (mean Spearman {{agree_mean}} at
lead-group x wave level, from {{agree_range}} for Saliency against SmoothGrad), about as much as IG agrees with the
model-agnostic edge map ({{agree_edge}}), and coarser lead-group summaries do not agree better (P5.1 not supported) [DEV].

## Localisation

IG with any baseline puts more relevance inside the clinical mask than a uniform map for all six subclasses
(coverage ratio CI above 1; up to {{loc_lafb}} for LAFB; {{loc_n}} per subclass) [DEV]. Yet the random map is "plausible" for CLBBB, IMI and LAFB and the edge detector for five subclasses. The
cause is in the metric, not the masks. For contribution maps a lead group sums its leads, so the limb group adds six
leads while each precordial group has one, and the uniform reference does not account for that: a random map gets
about twice its share on any mask that contains the limb group, and those are exactly the three where it passes.
P6 is reported as pre-registered, with this bias. A post-hoc analysis that I did not pre-register (D-044) divides each
coverage ratio by that of random maps on the same record with the same grouping. IG-low-pass then sits {{posthoc_lp}} times
above random, with CIs above 1 for all six subclasses, but the edge detector is also above random for {{posthoc_edge}} of them
[DEV]. So the localisation survives the correction, yet a model-agnostic map that only finds steep signal does almost
as well: much of what looks like clinical localisation is the QRS being where the signal changes fastest.

## Salience vs reliance

The artefact control worked only in part [DEV]. At $\rho = 0.9$ the model relies heavily on the spike (median
$|\Delta\mathrm{logit}|$ {{r9_rho9}} in the two seeds; CD AUROC with the spike present is 0.08-0.09 higher). At
$\rho = 0$ the CD AUROC does not change ($-0.001$ and $-0.002$), but the median $|\Delta\mathrm{logit}|$ is {{r9_rho0}}, above the pre-registered 0.1, so P7.1 fails in both seeds and P7.2 and P7.3 are inconclusive for every method.
Descriptively, IG, Input x Gradient, occlusion and Grad-CAM-1D already give the spike {{r9_cr0}} times its share of
relevance at $\rho = 0$, and IG up to {{r9_cr9}} times at $\rho = 0.9$, so a single map cannot separate salience from
reliance. Saliency and SmoothGrad stay at about 1 at $\rho = 0$ and roughly double at $\rho = 0.9$, the pattern a
method that tracks reliance would show; with P7 inconclusive this is not a verdict. The fold-10 probe set gives the final reading [FINAL].

## Trust scorecard

\Cref{tab:t2} combines the verdicts. With the development numbers no method reaches "trustworthy" and only
Grad-CAM-1D reaches "use with caution", on the strength of a P2.2 pass that R4b does not confirm [DEV]. The final
labels add P4.1 and the fold-10 verdicts [FINAL].

| Method | P2.1 | P2.2 | P3.3 | P3.6 | P5.2 | Label [DEV] | Label [FINAL] |
|---|---|---|---|---|---|---|---|
| Saliency | inconcl. | inconcl. | faithful | n/a | stable | not trustworthy | {{t2_f_saliency}} |
| SmoothGrad | inconcl. | inconcl. | faithful | n/a | stable | not trustworthy | {{t2_f_smoothgrad}} |
| Input x Gradient | inconcl. | inconcl. | not faithful | n/a | not stable | not trustworthy | {{t2_f_ixg}} |
| IG-zero | fail | inconcl. | not faithful | fail | not stable | not trustworthy | {{t2_f_ig_zero}} |
| IG-low-pass | fail | fail | not faithful | pass | stable | not trustworthy | {{t2_f_ig_lowpass}} |
| IG-NORM-beat | fail | inconcl. | faithful | pass | not stable | not trustworthy | {{t2_f_ig_normbeat}} |
| Occlusion | fail | fail | faithful | n/a | stable | not trustworthy | {{t2_f_occlusion}} |
| Grad-CAM-1D | inconcl. | pass | partially | n/a | not stable | use with caution | {{t2_f_gradcam1d}} |

Table: Trust scorecard (P9, R1 s0; P5.2 over seeds 0-4). P4.1 and P7.2 enter the final labels. \label{tab:t2}

# Actions and Insights

**What the model uses, and what follows for lead reduction.** Explanations and grouped permutation importance agree
on one point: the limb leads carry most of the evidence. Permuting the limb group lowers the AUROC by {{pfi_limb}} for
NORM, MI, STTC and CD, more than any precordial lead; for HYP the largest drop is V5 ({{pfi_hyp}}) [DEV, one seed]. The limb
group holds two independent signals against one per precordial lead, which explains part of that gap. The IG lead ranking
on val_a is II, I, V2, V1, V3, V5, V4, V6. This suggests that a reduced-lead device could work, and the retrained
models (ROAR) confirm half of it. Eight independent leads are as good as twelve (difference {{roar_k8}}, CI {{roar_k8_ci}}, equivalence P8.2 holds) [DEV], which is expected since the other four are computed from I and II. Below that
the explanations stop helping: the XAI-ranked subsets never beat random subsets of the same size (k = 1: {{roar_k1}}, CI
{{roar_k1_ci}}; k = 6: {{roar_k6}}, CI {{roar_k6_ci}}), and at k = 2 and 3 they coincide with the clinical
sets {I, II} and {I, II, V2} (P8.1 not met) [DEV]. At k = 1 the XAI choice (II) does beat the clinical single-lead
subset (I) by {{roar_xai_clin}}, and that clinical subset is worse than a random single lead {{roar_clin_rand}}.
Each subset was trained once, against two random subsets per size, so these are small comparisons. The fold-10 numbers and the no-retraining variant (KAR) are in the final run [FINAL].

**Fairness.** AUROC barely differs by sex ({{fair_auc}} for R1 s0) but the true-positive rate does: the largest
female-male TPR gap over classes is {{fair_gap}} at the val_a thresholds [DEV]. Reweighting the training data by sex and
age (R6) did not fix it: the gap fell by {{fair_r6}} in the three seeds, the pooled drop is {{fair_pool}} with a CI
from {{fair_pool_ci}}, and P8.3 fails (D-033) [DEV]. A post-processing ThresholdOptimizer with equal TPR across sexes,
fitted on val_a, closes the gap by {{fair_to}} on the same data. AUROC cannot change with a threshold method, but macro
F1 does ({{fair_f1}} for s0); this is in-sample, and only the fold-10 numbers say whether it transfers [FINAL].

**Noise.** Electrode-level noise augmentation (R7) did not improve AUROC on records annotated as noisy: on that subset
the AUROC changed by {{noise_seeds}}, pooled {{noise_pool}} (CI {{noise_pool_ci}}), so P8.4 fails [DEV].
Splitting by the PTB-XL quality annotations shows no gain on baseline drift ({{noise_drift_n}}) and a small loss on static noise
({{noise_static}}). Burst noise ({{noise_burst_n}}) is too rare to judge. Band-pass
filtering (R8) changes nothing measurable [DEV].

**Calibration and uncertainty.** Temperature scaling lowers the expected calibration error from {{cal_ece}} and
improves {{cal_classes}} of five classes (P8.6) [DEV, in-sample]. Conformal risk control [@angelopoulos2024crc], calibrated on
val_b for a recall of 0.9, gives an empirical recall of {{cal_recall}} on val_a with {{cal_size}} labels per record on average, the
same for women and men ({{cal_sex}}) [DEV]; fold 10 [FINAL]. Of everything in this audit, the prediction sets are
what I would show a clinician first: they say how many diagnoses remain plausible instead of drawing a heatmap.

**Shortcuts.** The R9 experiment was meant to test whether explanations reveal a shortcut. IG and its relatives
highlight the spike when the model depends on it, but they also highlight it when the model barely reacts to it, and
the $\rho = 0$ control was not blind enough to make P7 decisive. With these maps a cardiologist could not have told
a shortcut from a coincidence [DEV; FINAL].

**For cardiologists.** Measured by intervention (grouped permutation and wave ablation, one seed, val_a), the model
depends most on the limb group and on the QRS complex, and on the T wave for STTC [DEV]. For hypertrophy, removing the
QRS in V5 and V6 hurts most, which matches the lateral R-wave part of the voltage criteria but not the S waves in V1 or
V3 that Sokolow-Lyon and Cornell also use. That describes this model, not physiology, and it comes from the
interventions; the heatmaps that point the same way fail the randomisation checks.

# Discussion

**Where the explanations mislead.** In my view the most dangerous output of this audit is a plausible map. IG puts
its relevance inside the clinical mask for every subclass, yet a random map earns about twice its share on the masks
that contain the limb group, an edge detector localises nearly as well once that is corrected, and a fully randomised network yields maps whose magnitude ranking still correlates
about 0.5 with the trained model's. A cardiologist who sees the limb group light up for an inferior MI would read that
as confirmation, when much of the picture would be there anyway. The artefact control adds a second trap: attribution
on a spurious feature is not proof that the model uses it, and its absence is not proof that it does not. The safe
reading of a heatmap is as a local description of how the output responds to one kind of input change, partly driven
by the signal itself (IG-zero tracks signal amplitude, median 0.64), not as the reason for a decision.

**The controls themselves needed controlling.** Two pre-registered controls did not behave as designed. R4 did not fit
its shuffled labels, so a P2.2 pass against it was nearly free; R4b memorised its labels, and against it four verdicts
change. The
$\rho = 0$ artefact model reacted to the spike more than the bound allowed, which made P7 inconclusive. Both failures
showed up only because the criteria were fixed in advance. Completeness (P3.6) is
a third case: a relative error criterion punishes samples whose logit barely moves between input and baseline. On R1
s0 IG-zero was one sample over the allowance, and across five R1 seeds it fails on two. The localisation metric is a
fourth: its uniform reference ignores that the limb group sums six leads, which flatters any map on limb masks.

**Reproducibility.** Saliency and Input x Gradient maps did not reproduce between CPU and GPU at the pre-registered
$10^{-3}$ bound (6 of 44 maps; up to $6.9 \times 10^{-3}$). The differences sit in 2-7 samples per map, the maps keep a
Spearman correlation of at least 0.9997, and none of the 401 store-only metrics or flags changed (D-042). I report it
as a failure of the criterion, not of the conclusions.

**Deviations.** One change in \cref{tab:deviations} matters for interpretation: the seed pooling for the fairness
and noise interventions (D-033) was decided after the per-seed results, all negative; it cannot turn them positive,
but it was not pre-registered. P4.1 and the infill strategy were added late (D-039), before any of their results.

**Limitations.** The localisation target LAFB is a single SCP code while the subclass model has one output for
LAFB/LPFB. Everything comes from one dataset recorded with one device family, so none of this says how the model or
its explanations behave elsewhere. The probe sets are small (125 development, 250 final records), which widens every
CI and makes subgroup readings such as burst noise anecdotal. The wave segments come from an algorithm, not from
cardiologists.

**What clinical use would need.** Before any of these explanations is shown next to a prediction, I would want them
to pass randomisation, evidence that they track reliance in a valid artefact control, and a user study showing that
cardiologists make better decisions with them than without. Until then the defensible outputs are the calibrated
prediction sets and global importance measured by intervention.

\nocite{pollard2026physionet}
