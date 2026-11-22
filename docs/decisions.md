# Decisions log

One row per decision that fixes or changes something in docs/SPEC.md. Newest last. Never delete rows; supersede them.
Day-1 verification results (M0, M1) are recorded here too.

| ID | Date | Milestone | Decision | Alternatives considered | Reason | SPEC section |
|---|---|---|---|---|---|---|
| D-001 | design | — | Per-lead z-score normalisation fitted on train, inside NormalizedModel; models and explainers take mV | per-record z-score; shared limb-lead sigma | per-record removes absolute voltage needed for HYP; a shared limb sigma brings no benefit here | 2.5 |
| D-002 | design | — | Perturbations edit the 8 independent leads and propagate deltas to III, aVR, aVL, aVF | perturb any lead independently | single-limb-lead edits create physically impossible ECGs; delta propagation keeps untouched samples identical even if identities are not exact in the files | 3 |
| D-003 | design | — | All cross-method comparisons on the (7, T) group-time map | 12-lead maps | limb-lead credit is not separable among six leads that carry two signals | 3, 9 |
| D-004 | design | — | Explanations evaluated on the full 10 s record in one pass | benchmark windows | one attribution covers the whole record; gate G2 checks the performance cost | 2.5, 6 |

## Day-1 verification results
| Item | Result | Evidence |
|---|---|---|
| sig_name order | | results/checks/data_checks.json |
| sex coding | | |
| limb identity residuals (µV) | | |
| subclass list; ASMI in AMI? | | |
| ECGDeli fiducial rate and symbols | | |
| quality free-text: lead names parseable? | | |
| PTB-XL+ feature files and missingness | | |
| torchvision pin for torch 2.15.0 | | |
| CPU index syntax for uv | | |
| zennit 1.0.0 API (Gradient, composites, canonizers) | | |
| captum 0.9 LayerGradCam + interpolate in 1D | | |
| MAPIE 1.6 MultiLabelClassificationController signature | | |
| fairlearn ThresholdOptimizer prefit + predict_proba | | |
| interpret-core 0.7.8 EBM term importances API | | |
| TIMING repo license; CPD/CPP definitions | | docs/THIRD_PARTY.md |
| ICAI GPU model, driver, CUDA | | |
| Hook payload fields (stop_hook_active, permission_mode) | | |
| AI Act article numbering after Regulation (EU) 2026/1744 | | |
| INTV_ARCH (gate G2) | | |
