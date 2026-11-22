# PROGRESS

## Current state
- Active milestone: M0
- Last verified command + result: `...` -> ...
- Gates: G1 [ ] G2 [ ] G3 [ ] G4 [ ] G5 [ ]
- Tier status: Tier 0 [ ] Tier 1 [ ] Tier 2 [ ] Tier 3 [ ]
- INTV_ARCH: (decided at G2)

## Plan (days, milestones, gates)
| Day | Milestones | Gate at end of day |
|---|---|---|
| 1 | M0, M1 | G1: env installs, SHA OK, lead order and sex coding measured, GPU access confirmed |
| 2 | M2, M3, M4 | — |
| 3 | M5 (pilot), M6 (queue tonight) | G2 (midday): pilot val_a macro AUROC >= 0.90; epoch time -> INTV_ARCH; 10 s vs windows |
| 4 | M7, M8 (queue R5 XAI subsets tonight) | — |
| 5 | M9 | G3: core battery on probe_val for >= 5 methods + controls; else cut to saliency, ixg, ig, gradcam1d, occlusion |
| 6 | M10 (queue Tier 1 tonight) | G4: every rubric row below has a validation artefact; else skip Tier 1, M14 on day 7 |
| 7 | M11, M12 | — |
| 8 | M13, M14 | G5 (14:00): freeze; nothing new after the unlock |
| 9 | M15, M16 | Gradio only if the gallery is done by 18:00 |
| 10 | M17, buffer | — |

## Rubric coverage (fill with artefact paths; G4 requires every row on validation data)
| Rubric item (points) | Artefact | Status |
|---|---|---|
| Problem choice (1.5) | README problem/stakeholder section; report §1 | |
| Modelling and evaluation (1.0) | T1 (baselines, CIs, protocol) | |
| XAI: >= 1 global | F3 (profiles, grouped PFI) | |
| XAI: >= 1 local | F2 | |
| XAI: >= 1 evaluation / sanity check | F4, F5 | |
| Actionable use (2.0): before/after | T3 (KAR), T4 (thresholds), T6 (calibration, conformal) | |
| Critical reflection (2.5): agreement, randomisation, removal, misleading cases, stakeholder risks | F4-F7, T2, report §5 | |
| Reproducibility and communication (0.5) | make targets, README, CI, gallery | |

## Milestone log
### M? — <title> (date) — status: done | partial (reason)
- What changed:
- Key numbers (state the split: val_a / probe_val / probe_test / final):
- Decisions (and why) -> also in docs/decisions.md:
- Deviations from SPEC or PREREGISTRATION:
- Subagent verdicts (spec-reviewer / leakage-auditor / xai-critic):
- Open issues:
- Next step + kickoff prompt: M?+1

## Running jobs
| run_id | grid | config | seed | started | GPU | status |
|---|---|---|---|---|---|---|

## Artefacts
- probe_ids.json sha256:
- configs/prereg.yaml commit:
- configs/clinical_masks.yaml commit:
- results/main_run.txt:
- frozen_models.yaml:
- Checkpoint backup location:

## Parking lot (ideas out of scope for the current milestone)
-
