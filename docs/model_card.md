# Model card — ECG superdiagnostic classifier audited in ecg-xai-audit (DRAFT)

Draft written before the freeze (M14). Numbers marked [TBD-FINAL] come only from results/final/ after the human
unlocks the final evaluation; development numbers (val_a) are never reported here as performance.

## Model details
- Name: resnet1d_wang (main, R1), 1D residual network after Wang et al. 2017, re-implemented in PyTorch (no GPL code
  copied; docs/THIRD_PARTY.md); 509 573 parameters; input 12 leads x 10 s at 100 Hz in mV, per-lead z-score inside
  the model (NormalizedModel, fitted on train ids). Second architecture: xresnet1d50 (R3, 19.0 M parameters).
- Outputs: logits for 5 PTB-XL superclasses (NORM, MI, STTC, CD, HYP), multi-label; a 23-subclass model (R2) is used
  only for localisation of explanations.
- Training: folds 1-8 of PTB-XL 1.0.3, AdamW + OneCycle (max 30 epochs), early stopping on val_a macro AUROC
  (patience 8 from epoch 12), random 2.5 s crops; 5 seeds; trained on Kaggle GPUs (2x T4, torch 2.11.0+cu130;
  D-020, D-028); GPU runs are not bit-reproducible (deterministic algorithms in warn-only mode), CPU re-evaluation
  reproduces the stored validation AUROC within 1e-6.
- Version: code sha 597f401; run_id resnet1d_wang_superdiag_s0_597f401 (results/main_run.txt).

## Intended use
- Research and teaching: an object for an audit of explanation methods. **Not a medical device; not for clinical
  use.** No prospective validation, single-centre data (PTB, Berlin, 1989-1996).

## Factors and subgroups
- Sex and age bins (<40, 40-59, 60-79, >=80); signal quality flags (noise, baseline drift, static, burst, electrodes,
  pacemaker). Subgroup performance and TPR gaps: [TBD-FINAL] (T4, T5).

## Metrics
- Macro AUROC with patient-level bootstrap 95 % CI (1 000 resamples), AUPRC, Fmax, per-class AUROC; calibration
  (ECE, Brier) before / after temperature scaling; conformal recall and set size. Test results: [TBD-FINAL] (T1, T6).

## Explanations shipped with the model
- Methods audited: Saliency, Input x Gradient, Integrated Gradients (three baselines; default chosen by the
  pre-declared rule D-030), SmoothGrad, occlusion, Grad-CAM-1D, with random / input / edge controls; trust labels
  from the pre-registered scorecard (T2): [TBD-XAI].
- How to read them: lead-group level (limb plane, V1-V6), never a single limb lead; plausibility (agreement with
  clinical masks) is not faithfulness (P6.3).

## Caveats and limitations
- Label noise in PTB-XL statements; LAFB localisation uses the combined LAFB/LPFB output (D-016); wave segments are
  algorithmic (ECGDeli), not manual; 100 Hz removes high-frequency content; the label-randomisation control (R4)
  barely fits its shuffled labels (D-031), which weakens P2.2.
- Ethical considerations: risk that a plausible heatmap is read as a reason; automation bias; subgroup gaps
  [TBD-FINAL]; regulatory frame EU MDR and AI Act (high-risk via Annex I) discussed in the report.
