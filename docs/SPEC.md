# SPEC — ecg-xai-audit

Self-contained specification. If code and this spec disagree, stop and ask; do not silently change either.
Changes to the spec are recorded in docs/decisions.md (date, reason) and applied here by the human or with explicit approval.
Items marked VERIFY must be checked in milestone M1 (or the milestone named) and the result recorded in docs/decisions.md.

## 0. Goal, questions, out of scope

Goal: a reproducible, end-to-end audit of the explanations of a 12-lead ECG classifier.
Central question: **Can a cardiologist trust these explanations?**
Stakeholders: (1) a hospital cardiology service that would read the explanations; (2) the regulatory team of a
manufacturer preparing MDR / AI Act technical documentation.

Research questions (each maps to milestones and to docs/PREREGISTRATION.md):
- RQ1 What does the model use? Local and global explanations, compared with clinical criteria and with glass-box models.
- RQ2 Are explanations faithful to the model? Randomisation checks, deletion/insertion, retraining after removal.
- RQ3 Are explanations stable and robust? Seeds, architectures, physically consistent noise, agreement between methods.
- RQ4 Do explanations separate salience from reliance? Injected-artefact control with direct intervention.
- RQ5 Are explanations useful? Interventions with before/after metrics (lead reduction, fairness, noise, uncertainty).

Out of scope (whole project): 500 Hz data; datasets other than PTB-XL / PTB-XL+; transformers, S4, foundation models;
GPU training (all training runs on the laptop CPU, D-007); user studies with clinicians; explainers that need a trained explainer network
(TimeX, TimeX++, FIT); explanation-regularised training (attribution priors); LIME/KernelSHAP over single time points;
any claim of clinical fitness for use.

## 1. Environment

- Main: Python 3.12, managed by uv (`pyproject.toml` + `uv.lock`). Pins (PyPI, checked 2026-11-20):
  torch==2.15.0, numpy==2.5.5, scipy==1.18.1, pandas==3.1.1, scikit-learn==1.9.1, wfdb==4.3.1, captum==0.9.0,
  zennit==1.0.0, interpret-core==0.7.8, fairlearn==0.15.0, mapie==1.6.0, huggingface-hub==2.4.0, matplotlib==3.11.2,
  torchmetrics==1.9.0, pytest==9.2.0, gradio==6.32.0 (extra `demo` only).
  Unpinned, resolved and locked by uv at M0: ruff, safetensors, pyyaml, pyarrow.
  torchvision: the release matching torch 2.15.0 (VERIFY in M0; zennit depends on it).
  Optional: quantus==0.6.0 only if its M0 smoke test passes (nothing in `src/` depends on it).
- CPU torch wheels for laptop (WSL2 Ubuntu 22.04) and CI via a `[tool.uv]` index source (D-006). No GPU server is used
  (D-007): training, XAI and evaluation all run on CPU.
- Optional side env `envs/tint/` (Tier 3): Python 3.11, time-interpret==0.3.0. Used only by `envs/tint/run_masks.py`,
  which loads a `state_dict` and writes `.npz` attributions in the format of §8.4.
- Never in the main env: tsai, fastai, TSInterpret, time-interpret.

## 2. Data

### 2.1 Sources
- PTB-XL v1.0.3 (CC BY 4.0): `ptbxl_database.csv`, `scp_statements.csv`, `records100/`, `SHA256SUMS.txt`.
- PTB-XL+ v1.0.1 (CC BY 4.0): `features/` (`unig_features.csv`, `12sl_features.csv`, `ecgdeli_features.csv`,
  `feature_description.csv`) and the ECGDeli fiducial annotations
  `fiducial_points/ecgdeli/<NNNNN>/<ecg_id:05d>_points_{global,lead_<LEAD>}.atr` (wfdb, 500 Hz, event in `aux_note`;
  verified in M1, D-010).
- Location: `data/raw/ptbxl/1.0.3/`, `data/raw/ptbxl_plus/1.0.1/` (read-only; protected by hook).
- Download: `scripts/download_data.sh` (CSV + records100 only, or the `s3://physionet-open/ptb-xl/1.0.3/` mirror),
  then SHA256 check against `SHA256SUMS.txt`.

### 2.2 Day-1 data checks (`scripts/data_checks.py` -> `results/checks/data_checks.json`)
| Key | Content | Rule |
|---|---|---|
| `sig_name_order` | channel names as read by `wfdb.rdsamp` for 100 records | code reorders to `LEADS` by name, never by index |
| `sex_coding` | value counts of `sex`; the ~52 % value is male | recorded in docs/decisions.md |
| `limb_identity_uv` | RMS and p99 (µV) over folds 1-8 of III-(II-I), aVR+(I+II)/2, aVL-(I-II/2), aVF-(II-I/2) | "hold" if RMS <= 5 and p99 <= 20 (informational: perturbations use delta propagation, §3, either way) |
| `subclasses` | list and counts of `diagnostic_subclass`; whether ASMI is inside AMI | used by `subdiag_targets` and docs/CLINICAL_MASKS.md |
| `fiducials` | sampling rate of ECGDeli annotations, symbols present, % records with P/QRS/T on/off | rate expected 500 Hz -> divide indices by 5 |
| `quality_text` | 30 example strings per quality column; fraction naming specific leads | decides whether lead-level noise masks are possible |
| `features` | column counts and missingness of `unig_features.csv` | used by glass-box models |

### 2.3 Interfaces (`src/ecgxai/data/`)
```python
# labels.py
SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
LOCALISATION_SUBCLASSES = ("IMI", "AMI", "CLBBB", "CRBBB", "LVH", "LAFB")   # verified M1; LAFB = SCP code alone (D-016)
def load_metadata(root: Path) -> pd.DataFrame                    # index ecg_id; adds age_clipped (300 -> 90), sex_label
def superdiag_targets(meta, scp, min_likelihood: float = 0.0) -> np.ndarray          # (N, 5) uint8
def subdiag_targets(meta, scp, min_likelihood: float = 0.0) -> tuple[np.ndarray, list[str]]   # (N, K)
# splits.py
def make_splits(meta: pd.DataFrame, seed: int = 0) -> dict[str, np.ndarray]   # train, val_a, val_b, test -> ecg_ids
# cache.py
def build_cache(raw_root: Path, out_dir: Path) -> None
#   data/processed/ptbxl100_mv.npy   float32 (N_all, 12, 1000), mV, lead order LEADS, rows in meta order (mmap)
#   data/processed/meta.parquet      ecg_id, patient_id, strat_fold, age_clipped, sex_label, age_bin, quality flags, targets
#   data/processed/segments.npz      seg (N_all, 6, 1000) bool, sub (N_all, 3, 1000) bool, rpeaks (object), source (N_all,) str
# normalization.py
@dataclass
class Normalizer:            # per-lead z-score, fitted on train ids only, applied inside NormalizedModel
    mu: np.ndarray           # (12,) mV
    sigma: np.ndarray        # (12,) mV
    fitted_on: str           # sha256 of the sorted train ids
def fit_normalizer(x: np.ndarray, ids: np.ndarray) -> Normalizer
# dataset.py
class ECGDataset(torch.utils.data.Dataset):
    def __init__(self, ids, targets, crop_len: int | None, augment: Callable | None,
                 leads: tuple[str, ...] = LEADS, transform: Callable | None = None, sample_weights=None): ...
    def __getitem__(self, i) -> tuple[Tensor, Tensor, Tensor]   # x (L, crop_len or 1000) mV, y (C,), w ()
# quality.py
def quality_flags(meta) -> pd.DataFrame   # bool columns: static, burst, drift, electrodes, noisy (any of the four), paced
# segments.py
WAVES = ("P", "PR", "QRS", "ST", "T", "TP")                  # disjoint, every sample in exactly one (rest -> TP)
SUBWINDOWS = ("QRS_onset", "QRS_early", "QRS_terminal")      # overlap QRS; used only by clinical masks
def segment_masks(ecg_id: int) -> tuple[np.ndarray, np.ndarray, str]   # (6,1000) bool, (3,1000) bool, "ecgdeli"|"fallback"
def r_peaks(ecg_id: int) -> np.ndarray                                 # sample indices at 100 Hz
# electrode_noise.py
ELECTRODES = ("RA", "LA", "LL", "C1", "C2", "C3", "C4", "C5", "C6")
def electrodes_to_leads(e: Tensor) -> Tensor      # (..., 9, T) -> (..., 12, T): I=LA-RA, II=LL-RA, III=LL-LA,
                                                  # aVR=RA-(LA+LL)/2, aVL=LA-(RA+LL)/2, aVF=LL-(RA+LA)/2, Vi=Ci-(RA+LA+LL)/3
class ElectrodeNoise:   # training augmentation; adds electrodes_to_leads(noise) so derived limb leads stay consistent
    def __init__(self, p=0.5, wander_mv=0.3, emg_mv=0.05, burst_p=0.1, seed=None): ...
    def __call__(self, x: Tensor) -> Tensor
def gaussian_electrode_noise(shape, sigma_mv: float, generator) -> Tensor   # (N, 9, T); used by robustness metrics
# artifact.py
def inject_spike(x: np.ndarray, r_peaks: np.ndarray, amp_mv=1.5, electrode="LL", offset_ms=40) -> tuple[np.ndarray, np.ndarray]
#   returns (x_with_spike (12,1000), spike_mask (1000,) bool); spike = 1 sample on one electrode, 40 ms before each R peak
def assign_artifact(y_target: np.ndarray, rho: float, q: float = 0.3, seed: int = 0) -> np.ndarray   # (N,) bool
#   P(A=1 | y=1) = q + rho (1-q);  P(A=1 | y=0) = q (1-rho)
```
Noise model details: baseline wander = sum of 3 sinusoids in 0.05-0.5 Hz with random phase; EMG = Gaussian noise
band-limited to 20-45 Hz; bursts = 0.2-0.5 s Gaussian segments on one random electrode. 50 Hz mains is at Nyquist for
100 Hz data and is not simulated.

Fallback segment windows (used when ECGDeli fiducials are missing for a beat; at 100 Hz, R = R-peak sample):
P = [R-25, R-12), PR = [R-12, R-6), QRS = [R-6, R+6), ST = [R+6, R+20), T = [R+20, R+40), TP = the rest;
QRS_onset = [R-6, R-2), QRS_early = [R-6, R], QRS_terminal = [R+2, R+6). With fiducials: per-beat consensus across leads
(median of per-lead onsets/offsets). The `source` field is reported in every localisation table.

### 2.4 Splits and probe sets
- train = `strat_fold` 1-8; val = fold 9 split 50/50 by `patient_id` (seed 0) into `val_a` and `val_b`; test = fold 10.
- Records with no superclass are dropped (log the count; expected about 410).
- Allowed uses: `val_a` = early stopping, model selection, temperature, thresholds, ThresholdOptimizer, XAI
  hyperparameters, IG baseline choice, lead ranking, all development tables. `val_b` = conformal calibration only.
  `test` = `scripts/final_eval.py` and XAI on `probe_test*` with frozen checkpoints only (§12).
- `results/probe_ids.json` (fixed in M2, never regenerated; hook-protected after creation):
  ```json
  {"probe_val": [[ecg_id, "MI"], ...], "probe_test": [...], "probe_val_sub": [[ecg_id, "IMI"], ...],
   "probe_test_sub": [...], "rank_val": [ecg_id, ...], "seed": 0, "sha256": "..."}
  ```
  `probe_val`: 25 label-positive records per superclass + 25 NORM-only, from val_a. `probe_test`: 50 + 50 from test.
  `probe_val_sub`: up to 15 label-positives per localisation subclass (val_a); `probe_test_sub`: up to 30 (test).
  `rank_val`: 500 random val_a records (lead ranking, global profiles in development).
  Selection is by true label, never by prediction. Each pair (ecg_id, class) defines the explained target.

### 2.5 Preprocessing and normalisation
- No filtering in the main configuration (benchmark convention). Band-pass 0.5-40 Hz exists only as an intervention arm.
- Training input: random 2.5 s crops (250 samples). Evaluation and XAI: the full 10 s record in one pass.
- Normalisation: per-lead z-score (`Normalizer`) fitted on train ids only and applied inside `NormalizedModel`, so every
  model and every explainer takes mV. Per-record z-scoring is not used (it removes the absolute voltage HYP needs).

### 2.6 Leakage checklist (each item has a test)
| Leak | Prevention | Test |
|---|---|---|
| patient in two splits | strat_fold + val split by patient_id | `test_splits_patient_disjoint` |
| normaliser / imputer / scaler fitted on non-train data | fitting functions take ids; ids hashed into the object | `test_normalizer_fit_only_on_train`, `test_glassbox_fit_train_only` |
| decisions taken on test | thresholds, temperature, lead ranking, IG baseline, XAI hyperparameters on val_a | leakage-auditor subagent |
| conformal contamination | val_b read only by `calibration_conformal.py` | `test_val_b_usage` (grep-based) |
| repeated looks at test | fold-10 metrics only in `scripts/final_eval.py` | hook + `test_no_fold10_metrics_outside_final_eval` |
| probes chosen after results | probe_ids.json fixed in M2, sha256 in docs/dev/PROGRESS.md | `test_probe_ids_hash` |
| augmentation at evaluation | eval datasets use `augment=None` | `test_no_augment_eval` |
| criteria changed after results | configs/prereg.yaml committed before M9 runs; hook-frozen | `test_prereg_matches_doc` |

## 3. Leads and physically consistent perturbations

Physiology (Wagner et al. 2024, arXiv 2305.17043; Reyna et al., PhysioNet/CinC Challenge 2021): the limb leads III, aVR,
aVL and aVF are linear combinations of I and II (III = II - I, aVR = -(I+II)/2, aVL = I - II/2, aVF = II - I/2).
Consequences used throughout: (a) occluding, deleting, permuting or adding noise to one limb lead alone creates
physically impossible inputs, so every perturbation edits the 8 independent leads (I, II, V1-V6) and regenerates the
derived leads; (b) lead-reduction experiments choose among the independent leads; (c) limb-lead attributions are read
at limb-plane group level, never per single limb lead.

```python
# src/ecgxai/leads.py — single source of truth
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
LIMB = LEADS[:6]
INDEPENDENT = ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")
GROUPS = ("limb", "V1", "V2", "V3", "V4", "V5", "V6")          # the 7 lead groups used for all comparisons
TERRITORIES = {"limb": LIMB, "septal": ("V1", "V2"), "anterior": ("V3", "V4"), "lateral": ("V5", "V6")}  # coarse view
def derive_limb(i: Tensor, ii: Tensor) -> Tensor                # (..., T) x2 -> (..., 6, T) in LIMB order
def to_independent(x: Tensor) -> Tensor                         # (..., 12, T) -> (..., 8, T) channel selection
def from_independent(u: Tensor) -> Tensor                       # (..., 8, T) -> (..., 12, T) regenerating III, aVR, aVL, aVF
def propagate_delta(x: Tensor, du: Tensor) -> Tensor            # x + from_independent(du); untouched samples stay identical
def independent_grad(g: Tensor) -> Tensor                       # (..., 12, T) -> (..., 8, T): chain rule d f(from_independent(u)) / du
def limb_residual_uv(x: np.ndarray) -> dict[str, np.ndarray]    # per identity, per record RMS in µV
def aggregate_groups(a: Tensor, kind: Literal["contribution", "sensitivity"]) -> Tensor   # (N, 12, T) -> (N, 7, T)
#   contribution (IxG, IG, TIMING, LRP): signed sum over the leads of each group
#   sensitivity (Saliency, SmoothGrad): L2 norm of independent_grad over each group's independent leads (limb: I, II)
def group_segment(a_gt: Tensor, seg: Tensor) -> Tensor         # (N, 7, T), (N, 6, T) -> (N, 7, 6) sums
```

```python
# src/ecgxai/perturb.py
Strategy = Literal["zero", "mean", "interp", "infill"]
def replace_u(x: Tensor, mask_u: Tensor, strategy: Strategy, *, train_mean_mv: Tensor, donor: Tensor | None = None) -> Tensor
#   x (N,12,T) mV; mask_u (N,8,T) bool over INDEPENDENT; returns (N,12,T) via propagate_delta
#   zero: 0 mV | mean: per-lead train mean (from Normalizer.mu) | interp: linear interpolation in time between the
#   unmasked samples bordering each masked run | infill: same samples from a real donor ECG (see below)
def replace_groups(x, mask_g: Tensor, strategy, **kw) -> Tensor   # mask_g (N,7,T); limb -> I and II together
def donor_bank(split_ids, meta, segments) -> DonorBank            # NORM-only train records
#   infill donor for record x: the NORM train record with the closest median RR interval, shifted so that the first
#   R peaks coincide; deterministic given seed
```
`test_perturb.py` must assert, for every strategy and random masks: `limb_residual_uv(out)` equals `limb_residual_uv(x)`
within float32 tolerance, and unmasked samples are bit-identical.

## 4. Models (`src/ecgxai/models/`)
```python
def xresnet1d50(n_classes: int, in_leads: int = 12, kernel_size: int = 5, widen: float = 1.0) -> nn.Module
def resnet1d_wang(n_classes: int, in_leads: int = 12) -> nn.Module
# both expose: .last_conv_block (Grad-CAM layer), .embed(x) -> (N, D) penultimate features,
#              .blocks_for_randomisation() -> OrderedDict("head", "stage4", "stage3", "stage2", "stage1", "stem")
class NormalizedModel(nn.Module):   # forward(x_mV (N,12,T)) -> logits (N,C); normaliser as frozen buffers
class LeadSubsetModel(nn.Module):   # forward(x_mV (N,12,T)) -> logits of a model trained on a subset of INDEPENDENT leads
class IndependentInputWrapper(nn.Module):  # forward(u (N,8,T)) -> logits; x = from_independent(u) + residual of the
                                           # original record (so x is reproduced exactly when u is unchanged)
```
- xresnet1d50 written from the paper description (no code from GPL repositories): stem 3 x (Conv1d k=5 -> BN -> ReLU),
  channels 12->32->32->64, first stride 2, then MaxPool1d(3, 2, 1); 4 stages of bottleneck blocks (expansion 4),
  [3, 4, 6, 3] blocks, widths [64, 128, 256, 512], kernel 5; ResNet-D shortcuts (AvgPool + 1x1 conv); zero-init last BN
  gamma per block. Head (benchmark): concat pooling (avg+max) -> BN -> Dropout 0.25 -> Linear(·,128) -> ReLU -> BN ->
  Dropout 0.5 -> Linear(128, C). If the parameter count makes an epoch too slow (gate G2), use widen=0.5.
- resnet1d_wang: 3 residual blocks with 64-128-128 filters and kernels 8/5/3, global average pooling, Linear.
- Every ReLU is its own module with `inplace=False`; residual additions use a `ResidualSum` module (needed by zennit).

## 5. Config schema and run grid

`configs/train/*.yaml`, validated by `ecgxai.config.TrainConfig` (dataclasses; no hidden defaults in scripts):
```yaml
name: resnet1d_wang_superdiag
task: superdiag                 # superdiag | subdiag
model: {arch: resnet1d_wang}    # resnet1d_wang | xresnet1d50 (+ kernel_size: 5, widen: 1.0)
data:
  crop_len: 250
  leads: all                    # all | list of INDEPENDENT leads, e.g. [I, II, V2]
  augment: none                 # none | electrode_noise
  min_likelihood: 0.0
  sample_weights: none          # none | sex_age_inverse
  shuffle_labels: false         # true only for the label-randomisation model
  remove_segment: none          # none | P | PR | QRS | ST | T | TP  (removed by temporal interpolation, all splits)
optim: {name: adamw, lr: 1.0e-3, weight_decay: 1.0e-2, schedule: onecycle, pct_start: 0.3, epochs: 30, batch_size: 128}
train: {seed: 0, select_metric: val_a_macro_auroc, deterministic: true, num_workers: 4,
        early_stopping: {enabled: true, patience: 8, min_delta: 0.001, start_epoch: 12},   # epochs above = maximum
        checkpoint: best}             # best (by val_a macro AUROC) | last (R4 only)
artifact: {enabled: false, rho: 0.0, q: 0.3, target: CD, amp_mv: 1.5, electrode: LL, offset_ms: 40}
preprocess: {bandpass: none}    # none | [0.5, 40.0]
output_root: results/runs
```
run_id = `f"{name}_s{seed}_{git_short_sha}"`. Output dir `results/runs/<run_id>/`: config.yaml, model.safetensors,
normalizer.json, history.csv (epoch, loss, val_a_macro_auroc, lr, seconds), metrics_val.json, preds_val_a.npz,
preds_val_b.npz (logits, ids). `results/main_run.txt` holds the run_id of R1 seed 0 (written in M6).

Run grid (D-007, D-008: CPU only; main model resnet1d_wang; IDs denote roles, so R1 is always the main model and R3
the second architecture; INTV_ARCH = resnet1d_wang):
| ID | Arch | Task | Variant | Seeds | Runs | Tier |
|---|---|---|---|---|---|---|
| R1 | resnet1d_wang | superdiag | main | 0-4 | 5 | 0 (s0-2), 1 (s3-4) |
| R2 | resnet1d_wang | subdiag | localisation model | 0-2 | 3 | 0 (s0), 1 |
| R3 | xresnet1d50 | superdiag | second architecture | 0-2 | 3 | 0 (s0), 1 |
| R4 | resnet1d_wang | superdiag | shuffled labels, fixed 15 epochs (OneCycle sized to 15, no early stopping, last-epoch checkpoint) | 0 | 1 | 0 |
| R5 | resnet1d_wang | superdiag | lead subsets (§11.1): XAI k in {1,2,3,6}, clinical {I}, {I,II}, {I,II,V2}, 2 random per k in {1,2,3,6}, k=8 = [I, II, V1-V6] (own run, not R1 s0) | 0 | 16 (fewer if subsets coincide) | 0 (clinical, random, k=8, XAI k in 1,2,3), 1 (XAI k=6) |
| R6 | resnet1d_wang | superdiag | sex x age reweighting | 0-2 | 3 | 1 |
| R7 | resnet1d_wang | superdiag | electrode-noise augmentation | 0-2 | 3 | 1 |
| R8 | resnet1d_wang | superdiag | band-pass 0.5-40 Hz (level 2, optional) | 0-2 | 3 | 2 |
| R9 | resnet1d_wang | superdiag | artefact rho in {0, 0.5, 0.9} | 0-1 | 6 | 1 (rho 0, 0.9 s0), 2 |
| R10 | resnet1d_wang | superdiag | ROAR segment removal (top-1 XAI segment, 1 random segment; level 2, optional) | 0-1 | 4 | 2 |
Early stopping (max 30 epochs, OneCycle sized to 30 with pct_start 0.3 so the LR peaks near epoch 9; patience 8 epochs on
val_a macro AUROC, min_delta 0.001, counted only from epoch 12; best checkpoint kept) applies to every run except R4,
which must fit the shuffled labels (P1.4, P2.2): 15 epochs, OneCycle sized to 15, last-epoch checkpoint, no val_a selection; level 2 (R8, R10) is optional and first to be cut.
The intervention baseline is R1 s0-2. Grid cost and the cut rule are fixed in M5 (docs/MILESTONES.md).
`scripts/make_grid_configs.py --grid R5|R6|...` writes the YAML files; `scripts/launch_grid.sh <ID>` queues them.

## 6. Training (`src/ecgxai/train/`)
`train(cfg: TrainConfig) -> Path`. BCEWithLogitsLoss (per-sample weights when `sample_weights` is set); AdamW + OneCycleLR;
best epoch by val_a macro AUROC on full 10 s records (`checkpoint: best`); early stopping when val_a macro AUROC has not
improved by >= `min_delta` for `patience` epochs, counting only epochs >= `start_epoch` (`optim.epochs` = 30 is the
maximum; OneCycle is sized to it). R4 only: `early_stopping.enabled: false`, `epochs: 15`, `checkpoint: last`;
deterministic: `torch.use_deterministic_algorithms(True)`,
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.benchmark=False`; seeds via `ecgxai.utils.seed_everything`.
`--dry-run` runs one forward/backward batch and prints run_id and output dir. Gate G2 also records val_a macro AUROC
of the benchmark protocol (50 %-overlapping 2.5 s windows, element-wise max); if the single 10 s pass is worse by
> 0.01, fine-tune 3 epochs on 10 s inputs and record it.

## 7. Model evaluation and baselines

```python
# src/ecgxai/eval/
def macro_auroc(y, p) -> float; def per_class_auroc(y, p) -> np.ndarray; def macro_auprc(y, p) -> float
def fmax(y, p) -> float; def f1_at(y, p, thr) -> np.ndarray; def ece(y, p, n_bins=15) -> np.ndarray; def brier(y, p) -> np.ndarray
def bootstrap_ci(metric, y, p, cluster_ids, n=1000, seed=0, alpha=0.05) -> tuple[float, float, float]
#   resamples patients; redraws a resample if any class has no positive
def paired_bootstrap_diff(metric, y, p1, p2, cluster_ids, n=1000, seed=0) -> dict   # diff, ci_low, ci_high, p
def delong_test(y, s1, s2) -> tuple[float, float]          # fast DeLong, own implementation (~40 lines)
def fit_temperature(logits_val_a, y_val_a) -> np.ndarray   # (C,)
def choose_thresholds(y_val_a, p_val_a) -> np.ndarray      # per-class F1-optimal on val_a
```
Baselines (`src/ecgxai/glassbox/`, all fitted on train, hyperparameters on val_a):
| Baseline | Implementation |
|---|---|
| prevalence | constant scores (AUROC 0.5) |
| LR age+sex | `LogisticRegression(C=1.0)` one-vs-rest |
| LR features | `Pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C in {0.01, 0.1, 1}, max_iter=5000))` per label on Uni-G features + age + sex |
| EBM features | `interpret.glassbox.ExplainableBoostingClassifier(interactions=10, random_state=seed)` per superclass |
| CNN | R1 (and R3) |
`glassbox/regions.py`: `feature_region_map(feature_description) -> DataFrame(feature, group, wave)` maps each feature to
a (lead group, wave) cell by parsing its name (e.g. R amplitude in V5 -> (V5, QRS); QRS duration -> (all, QRS);
ST level in V2 -> (V2, ST); limb-lead features -> limb); unmapped features are listed, not dropped silently.
`region_importance(model, X, map) -> (7, 6)` aggregates EBM term importances (or |LR coefficient| x feature std) per cell.

## 8. XAI (`src/ecgxai/xai/`)

### 8.1 Protocol
```python
@dataclass
class Explanation:
    method: str
    kind: Literal["contribution", "sensitivity", "temporal"]   # temporal = no lead axis (Grad-CAM)
    native: Tensor        # (N, 12, T), (N, 7, T) or (N, 1, T)
    group_time: Tensor    # (N, 7, T): the common map used by every evaluation
Explainer = Callable[[nn.Module, Tensor, Tensor], Explanation]   # (NormalizedModel, x (N,12,T) mV, targets (N,) long)
EXPLAINERS: dict[str, Explainer]
METHOD_SETS = {"course": [...], "frontier": ["timing", "lrp_epsplus"], "controls": ["random", "input", "edge"]}
```
Rules: explain logits; `model.eval()`; float32; batch over records; one target per (record, class) pair.

### 8.2 Registry and parameters (defaults; tuned on probe_val only, choices recorded in docs/decisions.md)
| Name | Kind | Native | Implementation and parameters |
|---|---|---|---|
| saliency | sensitivity | 12 | `captum.attr.Saliency(m).attribute(x, target=c, abs=False)` |
| ixg | contribution | 12 | `InputXGradient(m).attribute(x, target=c)` |
| ig_zero / ig_lowpass / ig_normbeat | contribution | 12 | `IntegratedGradients(m, multiply_by_inputs=True).attribute(x, baselines=b, target=c, n_steps=64, method="gausslegendre", internal_batch_size=64, return_convergence_delta=True)`; raise to 128 steps if abs(delta) > 0.01 abs(f(x)-f(b)). Baselines: zero = 0 mV; lowpass = x low-pass filtered at 0.5 Hz (same zero-phase filter on every lead); normbeat = median NORM beat of train (computed on INDEPENDENT leads, derived regenerated) placed at the R peaks of x. All baselines must satisfy the limb identities (assert). |
| smoothgrad | sensitivity | 12 | own loop: mean over 32 samples of the gradient at x + electrodes_to_leads(noise), noise sigma = 0.1 x median lead-I std (train) |
| occlusion | contribution | 7 | own loop over lead groups x windows of 20 samples, stride 10; value = f(x) - f(replace_groups(x, window, "interp")), averaged over the windows covering each sample |
| gradcam1d | temporal | 1 | `LayerGradCam(m, last_conv_block).attribute(x, target=c)` then `LayerAttribution.interpolate(..., (T,), interpolate_mode="linear")` (VERIFY 1D in M7) |
| shapley_gs | contribution | 7 | `captum.attr.ShapleyValueSampling` on 42 players = 7 groups x 6 waves (per-record feature mask from segments), run on `IndependentInputWrapper` with baselines = train mean of the independent leads (captum replacement is then physically consistent), n_samples=25, perturbations_per_eval=32; spread uniformly over each player's samples; two sampling seeds to report Monte Carlo spread |
| timing | contribution | 12 | own implementation of TIMING (Jang et al., ICML 2025): MaskingIG with temporal segment masks shared by all 12 leads (n=5 segments, s_min=10, s_max=50 samples, 50 steps, 4 masks per step); coverage count per (lead, t) recorded; not complete by construction |
| lrp_epsplus | contribution | 12 | zennit `EpsilonPlusFlat(canonizers=[SequentialMergeBatchNorm()])`, `Gradient(model, composite)`; conservation check abs(sum(R) - logit) / abs(logit) < 0.05 excluding biases (API VERIFY in M11) |
| random | contribution | 12 | Gaussian, seed per record |
| input | contribution | 12 | a = x (amplitude control) |
| edge | sensitivity | 12 | a = abs(x[t] - x[t-1]) (edge-detector control) |
Example-based (not in the attribution registry):
- `native_guide(model, x, target, bank, threshold) -> dict(cf, n_beats, frac_time, l2_mv, valid, plausibility)`:
  nearest unlike neighbour = NORM-only train record with p_target < threshold, closest by cosine in `embed` space;
  beats aligned by R peaks; whole beats (all 12 leads, 50 ms cross-fade) swapped in order of IG beat relevance until
  p_target < threshold; plausibility = distance to the nearest NORM train record in embedding space.
- `nearest_neighbours(model, x, bank, k=5) -> (ids, cosine, labels)`; agreement of neighbour labels with the prediction.

### 8.3 Global
```python
def cohort_profile(group_time: Tensor, seg: Tensor, signed: bool = False) -> np.ndarray
#   (N,7,T),(N,6,T) -> (N,7,6) relative density: mass in cell / cell duration, divided by mean mass per sample; 1 = uniform
def grouped_pfi(model, x, y, unit: Literal["group", "independent_lead"], n_repeats=10, seed=0) -> pd.DataFrame
#   permute whole units (all samples of the unit's independent leads) across records, regenerate derived leads;
#   columns unit, class, delta_auroc_mean, delta_auroc_sd
def wave_ablation_importance(model, x, y, seg, strategies=("interp", "mean")) -> pd.DataFrame   # remove one wave, all leads
def group_wave_ablation(model, x, y, seg, strategy="interp") -> pd.DataFrame                 # 42 cells
def sensitivity_profile(model, x, targets, seg, quantiles=(0.5, 0.9, 0.99)) -> pd.DataFrame
#   per-record s(g, w) = L2 norm of independent_grad over (group g, wave w); columns class, group, wave, mean, q50, q90, q99, max
def glassbox_agreement(cnn_profile (7,6), glassbox_importance (7,6)) -> dict   # spearman, kendall, top-5 overlap per class
```
Development runs use `rank_val` / val_a; fold-10 versions of `grouped_pfi` and ablations run only in `final_eval.py`.

### 8.4 Storage
`AttributionStore(root).put(run_id, method, split, explanation, ids, classes)` ->
`results/xai/<run_id>/<method>/<split>.npz` with `native` (float16), `group_time` (float32), `ids`, `classes`, `targets`,
`meta` (json: parameters, git sha, seconds). Evaluation code reads the store and never recomputes attributions,
except randomisation checks and robustness metrics that need fresh explanations by definition.

## 9. XAI evaluation (`src/ecgxai/xai_eval/`)

All metrics return per-sample arrays; aggregation (median, IQR, skewness, kurtosis, patient-level bootstrap CI,
worst class) happens in `scripts/run_xai_eval.py`. Every table includes the `random`, `input` and `edge` controls.
Levels: `time` = the (7, T) group-time map flattened; `group_segment` = (7, 6) cells; `group` = (7,) sums.
Grad-CAM (temporal) is compared only at the temporal marginal (sum over groups).
```python
# randomization.py
def cascading_mprt(model, explainer, x, targets, order=("head","stage4","stage3","stage2","stage1","stem"), seed=0) -> pd.DataFrame
#   re-initialise conv/linear weights cumulatively with their default init; BN running stats unchanged;
#   columns step, sample, spearman_abs, spearman_signed, top10_iou (vs the original model's map)
def independent_layer_randomization(...) -> pd.DataFrame          # Tier 2: one block at a time
def label_randomization(explainer, model_real, model_shuffled, x, targets) -> pd.DataFrame
def random_logit(model, explainer, x, targets, y_true, seed=0) -> np.ndarray   # c' drawn among classes negative for the record
# faithfulness.py
def deletion_curve(model, x, gt_map, targets, strategy: Strategy, chunk=10, steps=21,
                   mode: Literal["deletion","insertion"] = "deletion", order: Literal["signed","abs"] = "signed",
                   donors=None) -> np.ndarray     # (N, steps) normalised: (f(x_k) - f(b)) / (f(x) - f(b))
#   features = 7 groups x 100 chunks of 10 samples; removal via replace_groups; samples with abs(f(x)-f(b)) < 0.1 excluded and counted
def random_floor(model, x, targets, strategy, n_rankings=10, seed=0, **kw) -> np.ndarray
def curve_auc(curves) -> np.ndarray
def comprehensiveness(model, x, gt_map, targets, strategy, ks=(0.05, 0.1, 0.2)) -> np.ndarray   # (N, 3)
def sufficiency(model, x, gt_map, targets, strategy, ks=(0.05, 0.1, 0.2)) -> np.ndarray         # (N, 3)
# robustness.py
def local_lipschitz(model, explainer, x, targets, n=20, noise_frac=0.05, keep_prediction=True, seed=0) -> np.ndarray
#   max over n perturbations x' = x + electrodes_to_leads(noise) of ||A(x)-A(x')||_2 / ||x-x'||_2 on group_time;
#   noise sigma set so lead-I noise std = noise_frac x median lead-I std; keep only x' with the same predicted label set
def avg_sensitivity(...) -> np.ndarray      # mean ||A(x)-A(x')|| / ||A(x)||
def amplitude_tracking(gt_map, x) -> np.ndarray   # Spearman(|A|, |X_g|); X_limb(t) = ||(I,II)(t)||, X_Vk = |Vk|
# agreement.py / stability.py
def rank_agreement(a1, a2, level, seg, k) -> dict[str, np.ndarray]   # spearman, kendall, topk (time 10 %, group_segment 5, group 2), sign_topk
def seed_stability(maps_by_seed: dict[int, Tensor], level, seg) -> pd.DataFrame     # all seed pairs
# localization.py
def clinical_mask(subclass: str, seg, sub, cfg) -> Tensor          # (N, 7, T) bool from configs/clinical_masks.yaml
def relevance_mass(a, mask) -> np.ndarray      # sum of A+ inside / sum of A+ (contribution); |A| for sensitivity
def relevance_rank(a, mask) -> np.ndarray      # |top-K(A) ∩ mask| / K, K = |mask|
def coverage_ratio(a, mask) -> np.ndarray      # relevance_mass / (|mask| / (7 T)); > 1 better than uniform
def mask_shift_sensitivity(a, mask, shifts=(-4, -2, 2, 4)) -> np.ndarray   # Tier 2
# complexity.py
def gini(a) -> np.ndarray; def entropy(a) -> np.ndarray
```
Thresholds and pass/fail rules: docs/PREREGISTRATION.md, machine copy `configs/prereg.yaml` (created in M9 before any
battery run). Clinical masks: docs/CLINICAL_MASKS.md, machine copy `configs/clinical_masks.yaml` (created in M9).
`scripts/make_tables.py --table T2` builds the trust scorecard (methods x checks, pass / fail / inconclusive).

## 10. Salience-vs-reliance control (`src/ecgxai/xai_eval/reliance.py`)
- Artefact: `inject_spike` on electrode LL (appears in II, III, aVF, aVR, aVL and, through the Wilson terminal, in V1-V6),
  1 sample, 1.5 mV, 40 ms before each R peak. Physically consistent by construction (electrode level).
- Training (R9): `assign_artifact` on the CD label with q = 0.3 and rho in {0, 0.5, 0.9}, applied to train and val_a.
  rho = 0 means the artefact is present in 30 % of records independently of the label.
- Measurements on the same records with and without the artefact (probe_val in development, probe_test after freeze):
  - artefact coverage ratio CR = (mass of |A| on artefact samples +-1, all groups) / (area fraction of those samples);
  - reliance by direct intervention: dlogit = f_CD(x + artefact) - f_CD(x) (equivalently, remove the artefact);
  - population reliance: macro and CD AUROC on val_a with artefacts assigned as in training vs all removed.
```python
def reliance_table(models_by_rho: dict[float, nn.Module], methods: list[str], x, rpeaks, targets) -> pd.DataFrame
#   columns rho, method, cr_median, cr_ci_low, cr_ci_high, abs_dlogit_median, spearman_cr_abs_dlogit, n
```
Ground truth for "the model uses the artefact" is the intervention, never the attribution.

## 11. Interventions (`src/ecgxai/interventions/`)
Each writes `results/interventions/<name>/table_val.csv` during development (val_a) with the columns below;
`final_eval.py` writes the fold-10 version to `results/final/<name>.csv`.

### 11.1 Lead reduction (`lead_reduction.py`)
- Ranking: mean over `rank_val` and classes of abs(IG contribution) per independent lead, computed as
  `to_independent`-space contribution u * independent_grad (default IG baseline from probe_val). Greedy by rank; k in {1,2,3,6,8}.
- Comparators: clinical sets k=1 {I}; k=2 {I, II} (information-equivalent to the 6 limb leads); k=3 {I, II, V2}
  (Challenge 2021 3-lead set); 3 random subsets per k (seeded); k=8 = all independent leads; 12-lead reference.
  Identical subsets are run once and labelled with all their names.
- KAR (no retraining): removed independent leads replaced by `replace_u(..., "mean")` on the 12-lead model.
- ROAR (retraining, R5, 1 seed): `data.leads` = the subset; same config otherwise. ROAR uses 2 of the 3 seeded random
  subsets per k in {1,2,3,6} (the first two; only the first if the M5 cut rule reaches that step); k=8 is its own run
  with `data.leads` = [I, II, V1-V6] (not R1 s0), so P8.2 compares two trained models.
- P8.2 (k = 8 vs 12) is tested on ROAR only. The KAR k = 8 row replaces no lead, so it equals the 12-lead model; it is
  reported as "identical by construction (control), not evidence".
- Columns: k, selection, leads, eval (kar|roar), seeds, macro_auroc, ci_low, ci_high, macro_auprc, pct_of_12lead,
  delta_vs_random, delta_ci_low, delta_ci_high, p_value, n_params, cpu_ms_per_record.
  Extra tables: per-class AUROC at k=3; AUROC at k in {1,2} by age bin (<60, 60-79, >=80).

### 11.2 Fairness (`fairness.py`)
- Groups: sex; age bins <40, 40-59, 60-79, >=80. `fairlearn.metrics.MetricFrame` with AUROC (own callable), TPR, FPR at
  val_a thresholds; `equalized_odds_difference` per class.
- Explanation differences: cohort profiles of correctly classified HYP and MI, female vs male, difference with bootstrap
  CI (and permutation test, Tier 2); linear probe sex <- `embed` (AUROC on val_a).
- Mitigations: (1) `ThresholdOptimizer(estimator=<prefit wrapper>, constraints="true_positive_rate_parity", prefit=True,
  predict_method="predict_proba")` per class, fitted on val_a (cannot change AUROC gaps; only TPR/FPR); (2) R6 reweighting.
- Columns (summary): model, mitigation, macro_auroc, auroc_F, auroc_M, auroc_ge80, auroc_lt60, max_tpr_gap_FM, max_eod,
  macro_f1. Long table: model, mitigation, attribute, group, class, auroc, tpr, fpr, n.

### 11.3 Noise and pacemaker audit (`noise_audit.py`)
- Subsets from `quality_flags`: clean, noisy, drift, static, burst, paced. Explanation: fraction of attribution mass in
  TP segments; difference noisy vs clean.
- Mitigations: R7 electrode-noise augmentation; R8 band-pass (Tier 2); flag-and-defer policy for paced records
  (AUROC on the accepted population vs coverage).
- Columns: model, subset, n, macro_auroc, ci_low, ci_high, tp_mass_fraction, deletion_auc_interp, coverage.

### 11.4 Calibration and conformal risk control (`calibration_conformal.py`)
- Temperature per class on val_a; ECE (15 bins) and reliability diagrams before/after.
- `mapie.risk_control.MultiLabelClassificationController(predict_function=calibrated_proba, risk="recall", method="crc",
  target_level=0.9)` -> `.calibrate(X_val_b, Y_val_b)` -> `.predict(X)` (signature VERIFY in M10).
- Uncertain cases: the 10 largest sets with their quality flags and per-candidate-label IG maps.
- Columns: model, ece_before, ece_after, brier, target_recall, empirical_recall, mean_set_size, set_size_F, set_size_M.

### 11.5 ROAR segment removal (`roar_segments.py`, Tier 2, level 2: optional)
- Top-1 wave by global XAI importance on rank_val (macro over classes) vs one random other wave; R10 retrains with
  `remove_segment`. Columns: removed_wave, selection, seeds, macro_auroc, ci_low, ci_high, delta_vs_full, delta_vs_random_ci.

## 12. Final evaluation and outputs
- M14: `results/frozen_models.yaml` lists every run_id used in the report (written by Claude, reviewed by the human).
  XAI on `probe_test*` runs only for run_ids in that file (`scripts/run_xai.py` refuses otherwise).
- The human creates `results/FINAL_EVAL_UNLOCKED`. `scripts/final_eval.py` (only entry point for fold-10 label metrics)
  computes model metrics with CIs, baselines, intervention tables, global PFI/ablations on test, the reliance table and
  the scorecard inputs, and writes `results/final/*.csv` + `results/final/MANIFEST.json` (git sha, run_ids, timestamps).
- Figures: `scripts/make_figures.py --fig <ID>|--all` -> `report/figures/<ID>.{pdf,png}` from results only.
  Tables: `scripts/make_tables.py --all` -> `report/tables/<ID>.{csv,tex,md}`.

## 13. End-to-end verification (whole project)
From a clean clone on CPU with released checkpoints:
`uv sync --frozen && make fetch-checkpoints && make data && make cache && make test-all && make figures && make tables && make gallery && uv run python scripts/check_outputs.py --area all`
reproduces every figure and table in report/ without training; `scripts/check_report_numbers.py` asserts that every
number in report/main.* appears in results/final/*.csv.
