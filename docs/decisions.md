# Decisions log

One row per decision that fixes or changes something in docs/SPEC.md. Newest last. Never delete rows; supersede them.
Day-1 verification results (M0, M1) are recorded here too.

| ID | Date | Milestone | Decision | Alternatives considered | Reason | SPEC section |
|---|---|---|---|---|---|---|
| D-001 | design | — | Per-lead z-score normalisation fitted on train, inside NormalizedModel; models and explainers take mV | per-record z-score; shared limb-lead sigma | per-record removes absolute voltage needed for HYP; a shared limb sigma brings no benefit here | 2.5 |
| D-002 | design | — | Perturbations edit the 8 independent leads and propagate deltas to III, aVR, aVL, aVF | perturb any lead independently | single-limb-lead edits create physically impossible ECGs; delta propagation keeps untouched samples identical even if identities are not exact in the files | 3 |
| D-003 | design | — | All cross-method comparisons on the (7, T) group-time map | 12-lead maps | limb-lead credit is not separable among six leads that carry two signals | 3, 9 |
| D-004 | design | — | Explanations evaluated on the full 10 s record in one pass | benchmark windows | one attribution covers the whole record; gate G2 checks the performance cost | 2.5, 6 |
| D-005 | 2026-11-22 | M0 | torchvision==0.29.1 for torch==2.15.0 | 0.29.2 (PyPI only); wait for 0.30 | no torchvision 0.30 exists; 0.29.1/0.29.2 declare `torch>=2.14.0`; 0.29.1 is the newest on the PyTorch CPU index | 1 |
| D-006 | 2026-11-22 | M0 | CPU wheels via `[[tool.uv.index]] name="pytorch-cpu" url="https://download.pytorch.org/whl/cpu" explicit=true` + `[tool.uv.sources] torch/torchvision = [{ index = "pytorch-cpu" }]` | per-platform markers; native Windows | one lock for laptop and CI; uv 0.12.22 resolves 103 packages. Environment (updated 2026-11-23): WSL2 Ubuntu 22.04 on the laptop, Python 3.12 (3.12.11, uv-managed `.venv`), torch 2.15.0+cpu / torchvision 0.29.1+cpu from the PyTorch CPU index; `uv sync --frozen` installs 71 packages from the same lock (uv 0.8.15, then 0.13.9 after upgrading the pip --user install; `uv lock --check` passes and uv.lock is byte-identical). Native Windows dropped: the hooks call `python3` (Microsoft Store stub there) and torch printed "access violation" warnings (see notes below) | 1 |
| D-007 | 2026-11-22 | M0 | Compute is CPU (human decision): main model resnet1d_wang, second architecture xresnet1d50, reduced run grid | GPU server queue of MILESTONES | human decision at project start; supersedes SPEC §0 "training on the laptop CPU" out-of-scope item and the GPU queue — the reduced grid is fixed at M6 and must be applied to SPEC §5 by the human | 0, 5 |
| D-008 | 2026-11-23 | M0 | D-007 applied to SPEC §0, §1, §5, §6, §11.1, §11.5, MILESTONES (CPU queue, M5 cost + cut rule), CLAUDE.md, README, PROGRESS, run-experiment skill (human-approved, incl. spec-review decisions a-f). Grid IDs keep their roles: R1 = main resnet1d_wang s0-4; R3 = xresnet1d50 s0-2; R2, R4-R10 on resnet1d_wang; INTV_ARCH = resnet1d_wang, intervention baseline R1 s0-2. R5 = XAI k in {1,2,3,6} + 3 clinical + 2 random per k in {1,2,3,6} + own k=8 run [I, II, V1-V6], 1 seed (16 runs; k=8 does not reuse R1 s0, so P8.2 is a real test); KAR keeps 3 random per k. P8.2 is tested on ROAR only; the KAR k=8 row is reported as "identical by construction (control), not evidence" (PREREGISTRATION unchanged). (a) Training: max 30 epochs, OneCycle sized to 30 (pct_start 0.3, LR peak near epoch 9); early stopping on val_a macro AUROC, patience 8, min_delta 0.001, counted only from epoch 12; best checkpoint kept. (f) R4: no early stopping, 15 epochs, OneCycle sized to 15, last-epoch checkpoint, no val_a selection (must fit shuffled labels for P1.4/P2.2; deviation from "all runs" by human choice). Level 2 (R8 band-pass, R10 segment ROAR) optional. Cut rule fixed now: budget 48 CPU hours; (b) estimate assumes 30 epochs per early-stopped run until R1 s0 finishes, then the rule is re-applied with measured epochs; (c) order R8/R10 -> R2 s1-2 -> R3 s1-2 -> R9 rho 0.5 / s1 -> R6/R7 to 1 seed -> R5 random 2 to 1 per k -> xresnet1d50 widen 0.5; never cut R1 s0-4, R2 s0, R3 s0, R4, R9 rho 0/0.9 s0, R5 XAI, clinical and k=8. (d) If the R5 random step is reached, P8.1 reports the random spread as not available | IDs by architecture (would require editing PREREGISTRATION P1.2/P5.3); OneCycle over 50 epochs with patience 5 (could stop in the high-LR phase); k=8 reusing R1 s0 (P8.2 trivially true); best-epoch selection for R4; cutting R9/R6/R7/R5 before R2/R3 extra seeds | keeps PREREGISTRATION valid; early stopping cannot fire before annealing; R4 must memorise to be a valid randomisation control; cut order removes runs no pre-registered criterion uses first | 0, 1, 5, 6, 11 |
| D-009 | 2026-11-23 | M0 | Cambio aclaratorio en PREREGISTRATION.md, aplicado por el humano antes de cualquier resultado (P1.1, P1.2, P1.4, P5.3, P8.1, P8.2) | dejar PREREGISTRATION sin cambios y documentar solo en D-008 | D-007/D-008 (cómputo en CPU, arquitecturas por función, ROAR k=8 propio, dispersión de aleatorios); no cambia ningún umbral ni criterio | PREREGISTRATION P1, P5, P8 |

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
| torchvision pin for torch 2.15.0 | 0.29.1 (+cpu) — see D-005 | `uv run python -c "import torchvision"` -> 0.29.1+cpu |
| CPU index syntax for uv | `[[tool.uv.index]]` explicit + `[tool.uv.sources]` — see D-006 | pyproject.toml, uv.lock |
| zennit 1.0.0 API (Gradient, composites, canonizers) | `zennit.attribution.Gradient(model=, composite=)`, `composites.EpsilonPlusFlat`, `canonizers.SequentialMergeBatchNorm` present; `attributor(x, one_hot)` -> (out, rel) | tests/unit/test_smoke_libs.py |
| captum 0.9 LayerGradCam + interpolate in 1D | imports OK; 1D shape check deferred to M7 (needs a model) | — |
| MAPIE 1.6 MultiLabelClassificationController signature | `mapie.risk_control.MultiLabelClassificationController(predict_function, risk='recall', method=None, target_level=0.9, confidence_level=None, rcps_bound=None, predict_params=arange(0,1,.01), n_jobs, random_state, verbose)`; predict_function returns (N, K) probabilities | tests/unit/test_smoke_libs.py |
| fairlearn ThresholdOptimizer prefit + predict_proba | keyword-only `ThresholdOptimizer(estimator=, constraints=, objective=, prefit=, predict_method='auto'\|'predict_proba'...)`; fit/predict check in M10 | — |
| interpret-core 0.7.8 EBM term importances API | `ebm.term_importances()` returns one value per term | tests/unit/test_smoke_libs.py |
| TIMING repo license; CPD/CPP definitions | | docs/THIRD_PARTY.md |
| ICAI GPU model, driver, CUDA | not used: CPU compute (D-007); no nvidia-smi on laptop | — |
| Hook payload fields (stop_hook_active, permission_mode) | | |
| AI Act article numbering after Regulation (EU) 2026/1744 | | |
| INTV_ARCH (gate G2) | resnet1d_wang, fixed by D-008 (not a G2 decision) | D-008 |

## Windows laptop notes (M0; native Windows dropped 2026-11-23, see D-006)
- Native Windows was dropped for WSL2 Ubuntu 22.04 because (a) `python3` resolves to the Microsoft Store stub, so the
  `.claude/settings.json` hooks (which call `python3`) did not run, and (b) torch CPU conv printed
  "Windows fatal exception: access violation" under faulthandler.
- On WSL2 the hooks run with the system `/usr/bin/python3` (3.10.12; stdlib only) and return the expected exit codes
  (2026-11-23), and `make test` shows no "access violation" output, so the note that called it benign is withdrawn.
- `tests/data/` was an empty directory on Windows and was not in git; the clone lacked it and `make test` failed
  (`file or directory not found: tests/data`; same failure in CI run 45087728412). Root cause: `.gitignore` had `data/`,
  which ignores every directory named `data` (also the future `src/ecgxai/data/` package). Changed to `/data/` (repo
  root only) and added `tests/data/.gitkeep`.
