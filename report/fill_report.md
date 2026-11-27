# Report fill: what is left

Keys filled: 82 of 82.

## Missing keys
- none

## Claims written on development numbers that change on fold 10
- P3.3 faithful set: development ['ig_normbeat', 'occlusion', 'saliency', 'smoothgrad'] -> fold 10 ['saliency', 'smoothgrad']
- P3.3 partially faithful (non-control): development ['gradcam1d'] -> fold 10 ['ig_lowpass', 'ig_normbeat', 'ig_zero', 'ixg', 'occlusion']
- P3.6 fails (R1 s0): development ['ig_zero'] -> fold 10 []
- random map plausible (P6.1): development ['CLBBB', 'IMI', 'LAFB'] -> fold 10 ['CLBBB', 'CRBBB', 'IMI', 'LAFB']
- T2: methods labelled use with caution: development ['gradcam1d'] -> fold 10 []
- ROAR: XAI beats random at some k: development False -> fold 10 True
- KAR: XAI beats random at some k: development False -> fold 10 True
- P8.2 equivalence holds: development True -> fold 10 False
- ThresholdOptimizer P8.3 per seed (dev: all True, in-sample): development [True, True, True] -> fold 10 [False, True, False]
- PFI: V5 is the largest drop for HYP: development V5 -> fold 10 limb

## Sentences to edit by hand (val_a / in-sample / development / markers)
- 3: Numbers marked are development numbers (val_a, or the 125-record development probe set) from the official GPU
- 4: outputs; the final version replaces them with fold-10 numbers [FINAL].
- 9: seeds on val_a (fold 10 0.927 for seeds 0-2, against a reference of 0.921-0.930). The second architecture is no better
- 15: | Model | Macro AUROC [val_a, n = 1 076] | Fold 10 |
- 57: for every method and for the random floor, and counted: valid of all: infill 124/125, interp 121/125, mean 121/125, zero 121/125 (development, probe_val); on fold 10 valid of all: infill 247/250, interp 246/250, mean 246/250, zero 249/250.
- 59: IG completeness (P3.6) decided the default baseline. On the four development runs, IG-zero fails on R1 s0, R2 and R3
- 61: five R1 seeds, also on s3 (10/125); IG-low-pass fails on R3 (23/125); IG-NORM-beat passes everywhere (development probe set; these runs fixed the default baseline). The failing samples have a small logit
- 65: same baseline wins with the mean strategy alone (development). The chosen baseline then turns out not to be faithful under
- 72: pre-registered bound (median average sensitivity below 0.5), the controls included (development, probe_val); on fold
- 75: and 4.7-7.4 times as much for SmoothGrad, Input x Gradient and Saliency (development, probe_val); on fold 10
- 109: method that tracks reliance would show; with P7 inconclusive this is not a verdict. The fold-10 probe set gives the final reading [FINAL].
- 113: \Cref{tab:t2} combines the verdicts. With the development numbers no method reaches "trustworthy" and only
- 115: labels add P4.1 and the fold-10 verdicts [FINAL].
- 117: | Method | P2.1 | P2.2 | P3.3 | P3.6 | P5.2 | Label | Label [FINAL] |
- 136: on val_a is II, I, V2, V1, V3, V5, V4, V6. This suggests that a reduced-lead device could work, and the retrained
- 143: Each subset was trained once, against two random subsets per size, so these are small comparisons. The fold-10 numbers and the no-retraining variant (KAR) are in the final run [FINAL].
- 146: female-male TPR gap over classes is 0.06-0.10 at the val_a thresholds. Reweighting the training data by sex and
- 149: fitted on val_a, closes the gap by -82-51 % on the same data. AUROC cannot change with a threshold method, but macro
- 150: F1 does (0.746 to 0.730 for s0); this is in-sample, and only the fold-10 numbers say whether it transfers [FINAL].
- 159: improves four of five classes (P8.6) [in-sample]. Conformal risk control [@angelopoulos2024crc], calibrated on
- 160: val_b for a recall of 0.9, gives an empirical recall of 0.909 on val_a with 1.83 labels per record on average, the
- 161: same for women and men (1.83 vs 1.83); fold 10 [FINAL]. Of everything in this audit, the prediction sets are
- 169: **For cardiologists.** Measured by intervention (grouped permutation and wave ablation, one seed, val_a), the model
- 206: its explanations behave elsewhere. The probe sets are small (125 development, 250 final records), which widens every
