# Pre-registration of evaluation criteria — ecg-xai-audit

Fixed before any attribution or intervention result is seen. This file is hook-protected: Claude cannot edit it.
In M9, before any battery run, its numbers are copied verbatim into `configs/prereg.yaml` and committed; the commit
hash goes into PROGRESS.md. A test (`test_prereg_matches_doc`) checks that the YAML matches this file.
Rules: every criterion is reported as pass / fail / inconclusive exactly as defined here; a failed criterion is reported
as failed, never reinterpreted; any deviation (e.g. a check that could not be run) goes to docs/decisions.md with the
reason and is shown in the report. Thresholds marked [J] are engineering judgements chosen a priori.

## P0. Statistical conventions
- Unit of resampling: patient. Bootstrap: 1000 resamples, seed 0, percentile 95 % CI (alpha=0.05, two-sided).
- Paired comparisons reuse the same resample indices. Multiple per-class tests: Holm correction.
- Per-sample XAI metrics are reported as distributions: median, IQR, skewness, kurtosis, and the worst class.
- Development numbers come from val_a / probe_val; reported numbers from test / probe_test after the freeze (M14).
- "CI excludes 0" means the 95 % CI of the stated difference lies entirely on the stated side of 0.

## P1. Model gates
| ID | Criterion | Threshold |
|---|---|---|
| P1.1 | Pilot (10 epochs, R1 config = resnet1d_wang (D-008), seed 0, CPU) val_a macro AUROC | >= 0.90, else debug before the grid |
| P1.2 | Main model R1 (resnet1d_wang, D-008) seeds 0-2, val_a macro AUROC (mean) | >= 0.91 [J]; benchmark reference on test is 0.921-0.930 |
| P1.3 | 10 s single pass vs benchmark windowed protocol on val_a | difference <= 0.01, else fine-tune 3 epochs on 10 s |
| P1.4 | Label-randomisation model R4 (resnet1d_wang, fixed 15 epochs, no early stopping, last-epoch checkpoint) | train macro AUROC reported; val_a macro AUROC in [0.45, 0.55] |

## P2. Randomisation checks (per method, on probe_val / probe_test, level `time`)
| ID | Criterion | Pass | Fail |
|---|---|---|---|
| P2.1 | Cascading MPRT: median spearman_abs after randomising head + stage4 | < 0.2 | > 0.5 after randomising all blocks |
| P2.2 | Label randomisation: median spearman_abs between R1 s0 and R4 maps | < 0.2 | > 0.5 |
| P2.3 | Random logit: median spearman_abs between target and random negative class | < 0.5 [J] | > 0.8 |
Values between pass and fail are "inconclusive". `input` and `edge` controls are model-independent (similarity 1) and
`random` is the floor; they are shown as references, not scored. MPRT is reported with the caveat of Binder et al.
(CVPR 2023) for residual networks; the Tier 2 independent-layer variant is reported if run.

## P3. Faithfulness (deletion / insertion, level `time`, chunk 10 samples)
| ID | Criterion | Rule |
|---|---|---|
| P3.1 | Relative improvement over random floor, per strategy s in {zero, mean, interp, infill}: (AUC_rand - AUC_m) / AUC_rand for deletion (insertion: (AUC_m - AUC_rand) / AUC_rand) | method "faithful under s" if >= 0.15 and paired bootstrap CI of AUC_rand - AUC_m excludes 0 |
| P3.2 | Informative strategy | s is "informative" if at least one non-control method is faithful under s; non-informative strategies are reported but excluded from P3.3 |
| P3.3 | Overall faithfulness | "faithful" if faithful under all informative strategies; "partially" if under >= half; else "not faithful" |
| P3.4 | Ranking robustness across strategies | Kendall tau between method rankings for every strategy pair; reported, no threshold |
| P3.5 | Comprehensiveness / sufficiency at k = 5, 10, 20 % | reported vs random; method must beat random at k = 10 % (CI excludes 0) to be listed as "comprehensive" / "sufficient" |
| P3.6 | IG completeness | abs(delta) < 0.01 abs(f(x) - f(b)) for >= 95 % of samples, else n_steps 128 and re-check |
| P3.7 | ROAR segment removal (Tier 2) | top-1 XAI wave removal lowers macro AUROC more than random-wave removal, CI excludes 0 |

## P4. Robustness and amplitude tracking
| ID | Criterion | Rule |
|---|---|---|
| P4.1 | Avg sensitivity under physically consistent noise (noise_frac 0.05) | "robust" if median < 0.5 [J]; reported with LLE |
| P4.2 | Amplitude tracking | "amplitude-tracking" flag if median Spearman(abs(A), abs(X)) > 0.6 [J] (Gumpfer et al. 2026 report 0.69 for IG) |

## P5. Agreement and stability
| ID | Hypothesis / criterion | Rule |
|---|---|---|
| P5.1 | H-agree: agreement between methods rises with coarser granularity | median pairwise Spearman at `group` > `group_segment` > `time`; paired bootstrap of each difference; supported if both CIs exclude 0 |
| P5.2 | Seed stability (R1 seeds 0-4) at `group_segment` | "stable" if median pairwise Spearman >= 0.7 [J] |
| P5.3 | Architecture stability (R1 s0 resnet1d_wang vs R3 s0 xresnet1d50, D-008) at `group_segment` | reported; compared with P5.2 |
| P5.4 | H-seed-vs-method: disagreement between methods exceeds disagreement between seeds of one method | supported if median method-pair Spearman < median seed-pair Spearman (CI excludes 0) |

## P6. Localisation against clinical masks (docs/CLINICAL_MASKS.md; subclass model R2, probe_*_sub)
| ID | Criterion | Rule |
|---|---|---|
| P6.1 | Coverage ratio per subclass | method "plausible for subclass" if bootstrap 95 % CI lower bound of the median coverage ratio > 1 |
| P6.2 | Worst case | the minimum over subclasses of the median coverage ratio is reported for every method |
| P6.3 | Plausible is not faithful | a method may be called "plausible and faithful" only if it also satisfies P3.3 "faithful" or "partially" |

## P7. Salience vs reliance (rho in {0, 0.5, 0.9})
| ID | Criterion | Rule |
|---|---|---|
| P7.1 | Validity of the control | at rho = 0, median abs(dlogit) < 0.1 logit and population CD AUROC change < 0.005 (model does not rely on the artefact); at rho = 0.9, median abs(dlogit) > 0.5 logit. If either fails, P7.2-P7.3 are "inconclusive" |
| P7.2 | Salience false positive | method marks salience if, at rho = 0, the CI lower bound of the median coverage ratio CR > 1 |
| P7.3 | Reliance tracking | method tracks reliance if median CR increases monotonically with rho and Spearman(CR, abs(dlogit)) pooled over rho models >= 0.5 |

## P8. Interventions
| ID | Intervention | Success criterion |
|---|---|---|
| P8.1 | Lead reduction, per k in {1, 2, 3, 6} | "XAI beats random" if paired bootstrap of macro AUROC (XAI - mean of random subsets; KAR: 3 random per k; ROAR: 2 random per k; 1 per k only if the pre-registered cut rule reaches that step, in which case spread is reported as not available) has CI excluding 0 (> 0); "XAI matches clinical" if CI of (XAI - clinical) includes 0 or abs(diff) < 0.005 |
| P8.2 | Lead reduction, k = 8 vs 12 (ROAR: own k = 8 run on [I, II, V1-V6], not the 12-lead R1 s0; D-008) | expected equivalence: abs(diff) < 0.005 [H] |
| P8.3 | Fairness mitigation | "successful" if max TPR gap F-M (over classes) drops by >= 50 % and macro AUROC drops by <= 0.005 |
| P8.4 | Noise mitigation | "successful" if macro AUROC on the noisy subset improves with CI excluding 0 and clean-subset AUROC drops by <= 0.005 |
| P8.5 | Conformal | empirical recall on test >= 0.89 (target 0.9 minus 0.01 tolerance); set size reported overall and by sex |
| P8.6 | Calibration | ECE after temperature scaling lower than before for >= 4 of 5 classes |

## P9. Trust scorecard (Table T2)
A method is labelled for the report as:
- **trustworthy (within this audit)**: passes P2.1 and P2.2, P3.3 "faithful", P4.1 "robust", and is not flagged by P7.2;
- **use with caution**: passes P2.1 or P2.2 and P3.3 at least "partially";
- **not trustworthy**: anything else.
Plausibility (P6) is shown in a separate column and never upgrades the label.
