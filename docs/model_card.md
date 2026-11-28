# Model card: the ECG classifier audited in ecg-xai-audit

Draft before the frozen evaluation. [FINAL] marks numbers that come only from results/final; [DEV] marks development
numbers (val_a), which describe the model but are not its test performance.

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
validated prospectively, and was trained on data from one archive (PTB, Berlin, 1989-1996; several recording sites, a few Schiller device models). It should not inform any
clinical decision.

## Performance

Macro AUROC 0.936 on val_a, averaged over five seeds [DEV]; fold 10 with a patient-level bootstrap CI [FINAL]. An
EBM on PTB-XL+ features reaches the same 0.936 on val_a [DEV], so the deep model buys little discrimination over an
interpretable one. After temperature scaling the expected calibration error is 0.025 [DEV]; conformal prediction sets
calibrated for a recall of 0.9 reach 0.924 with 1.8 labels per record on average [DEV]; fold 10 [FINAL].

## Subgroups

AUROC is the same for women and men on val_a (0.935 vs 0.935) [DEV], but the largest true-positive-rate gap between
them over classes is 0.08-0.11 at fixed thresholds. Reweighting the training data did not close it. A
ThresholdOptimizer fitted on val_a is evaluated on fold 10 [FINAL]. By age, AUROC is highest under 40 (0.960, n = 142)
and lowest at 80 and above (0.920, n = 132) [DEV]. Noise augmentation did not improve performance on noisy recordings
[DEV].

## Explanations

Eight methods were audited against pre-registered criteria: Saliency, SmoothGrad, Input x Gradient, Integrated
Gradients with zero, low-pass and NORM-beat baselines (low-pass is the default, chosen by a rule fixed in advance),
occlusion and Grad-CAM-1D, always next to random, input and edge controls. None passes the weight-randomisation
check and none is labelled trustworthy on the development data [DEV]; final labels [FINAL]. Read any map at the level
of lead groups (limb, V1-V6), never a single limb lead, and remember that a map that agrees with clinical knowledge
is not evidence that the model used that knowledge.

## Limitations and risks

PTB-XL statements are partly machine-generated and carry label noise. The localisation target LAFB uses the code LAFB
alone while the subclass model has a joint LAFB/LPFB output. Wave segments come from an algorithm (ECGDeli), and 100 Hz
removes high-frequency content. The main risk in use is automation bias: a plausible heatmap read as a reason for a
diagnosis. The regulatory frame (EU MDR, AI Act high-risk systems) is discussed in the report.
