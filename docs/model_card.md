# Model card: the ECG classifier audited in ecg-xai-audit

Numbers are from the frozen evaluation on fold 10 (2 158 records, 1 877 patients) unless marked as val_a
(development). The report (report/main.pdf) gives every number with its interval and caveats.

## What it is

resnet1d_wang, a 1D residual network after Wang et al. (2017), re-implemented in PyTorch without copying any GPL code
(docs/THIRD_PARTY.md). It has 509 573 parameters and takes 12 leads x 10 s at 100 Hz in mV; a per-lead z-score fitted
on the training ids sits inside the model. It outputs logits for the five PTB-XL superclasses (NORM, MI, STTC, CD,
HYP) as a multi-label task. The main run is resnet1d_wang_superdiag_s0_597f401 (code sha 597f401); four more seeds,
a second architecture (xresnet1d50, 19.0 M parameters) and a 23-subclass model used only to localise explanations
come from the same code.

I trained it on folds 1-8 of PTB-XL 1.0.3 with AdamW and one-cycle scheduling (at most 30 epochs), early stopping on
val_a macro AUROC, and random 2.5 s crops. Training ran on NVIDIA T4 GPUs (torch 2.11.0+cu130; three control and lead-subset
runs on an NVIDIA H200 MIG slice) and is not bit-reproducible; re-evaluating the stored checkpoints on a CPU reproduces the validation AUROC to within 1e-6.

## Intended use

An object to audit explanation methods on, for research and teaching. It is not a medical device, has never been
validated prospectively, and was trained on data from one archive (PTB, Berlin; several recording sites, a few Schiller device models). It should not inform any
clinical decision.

## Performance

Macro AUROC on fold 10 is 0.927 averaged over five seeds (seed 0: 0.927, patient-level bootstrap 95 % CI
0.919-0.935), against 0.961 on the training folds and 0.936 on val_a. An EBM on PTB-XL+ features reaches 0.931
(0.924-0.938): a comparable observed macro AUROC, with equivalence not tested (paired difference +0.004, CI -0.0004 to
0.008, exploratory). Temperature scaling (one temperature per class, fitted on val_a) lowers the expected calibration
error from 0.028 to 0.023. Conformal prediction sets calibrated on val_b for a recall of 0.9 reach 0.909 with 1.83
labels per record.

## Subgroups

On fold 10 the model separates classes less well for women than for men (macro AUROC 0.917 against 0.936, seed 0;
1 048 and 1 110 records), and the largest absolute female-male gap in true-positive rate over classes is 0.06-0.10
over seeds. Reweighting the training data by sex and age widened the gap, and a ThresholdOptimizer fitted on val_a
halved it for one seed and widened it for two. The conformal sets have the same size for both sexes but a lower
recall for women (0.893 against 0.924; difference -0.031, CI -0.054 to -0.007, exploratory). By age, AUROC is lowest
at 80 and above (0.888, seed 0, 321 records). Noise augmentation did not improve performance on noisy recordings.

## Explanations

Eight methods were audited against pre-registered criteria: Saliency, SmoothGrad, Input × Gradient, Integrated
Gradients with zero, low-pass and NORM-beat baselines (low-pass is the default, chosen by a rule fixed in advance),
occlusion and Grad-CAM-1D, always next to random, input and edge controls. None passes the weight-randomisation
check and, with this battery and these sample sizes, none meets all the pre-registered criteria on fold 10. For
Saliency and SmoothGrad, which are faithful and stable, that reflects inconclusive randomisation checks rather than a
demonstrated failure; the artefact control was not valid at its pre-registered bound. Read any map at the level
of lead groups (limb, V1-V6), never a single limb lead, and remember that a map that agrees with clinical knowledge
is not evidence that the model used that knowledge.

## Limitations and risks

PTB-XL statements are partly machine-generated and carry label noise. The localisation target LAFB uses the code LAFB
alone while the subclass model has a joint LAFB/LPFB output. Wave segments come from an algorithm (ECGDeli), and 100 Hz
removes high-frequency content. The main risk in use is automation bias: a plausible heatmap read as a reason for a
diagnosis. The regulatory frame (EU MDR, AI Act high-risk systems) is discussed in the report.
