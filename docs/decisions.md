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
| D-006 | 2026-11-22 | M0 | CPU wheels via `[[tool.uv.index]] name="pytorch-cpu" url="https://download.pytorch.org/whl/cpu" explicit=true` + `[tool.uv.sources] torch/torchvision = [{ index = "pytorch-cpu" }]` | per-platform markers | one lock for laptop and CI; uv 0.12.22 resolves 103 packages | 1 |
| D-007 | 2026-11-22 | M0 | Compute is CPU (human decision): main model resnet1d_wang, second architecture xresnet1d50, reduced run grid | GPU server queue of MILESTONES | human decision at project start; supersedes SPEC §0 "training on the laptop CPU" out-of-scope item and the GPU queue — the reduced grid is fixed at M6 and must be applied to SPEC §5 by the human | 0, 5 |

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
| INTV_ARCH (gate G2) | | |

## Windows laptop notes (M0)
- GNU Make 4.4.1 installed with `winget install ezwinports.make` (needs a new shell for PATH).
- `python3` resolves to the Microsoft Store stub, so the `.claude/settings.json` hooks (which call `python3`) do not run
  on this laptop; the human decides whether to change them to `python`.
- torch CPU conv prints "Windows fatal exception: access violation" under faulthandler (first-chance SEH caught inside
  torch); outputs are correct and tests pass. Benign; ignore.
