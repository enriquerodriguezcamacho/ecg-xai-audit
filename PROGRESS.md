# PROGRESS

## Current state
- Active milestone: M2
- Last verified command + result: M1 verification (`make data && make checks && ... pytest ...`) -> exit 0, 20 passed;
  `make lint && make test` -> 28 passed (2026-11-23)
- Gates: G1 [x] G2 [ ] G3 [ ] G4 [ ] G5 [ ]
- Tier status: Tier 0 [ ] Tier 1 [ ] Tier 2 [ ] Tier 3 [ ]
- INTV_ARCH: resnet1d_wang (fixed by D-007/D-008; main model R1)

## Plan (days, milestones, gates)
| Day | Milestones | Gate at end of day |
|---|---|---|
| 1 | M0, M1 | G1: env installs, SHA OK, lead order and sex coding measured, CPU env on WSL2 confirmed |
| 2 | M2, M3, M4 | — |
| 3 | M5 (CPU pilot), M6 (start CPU queue) | G2 (midday): pilot val_a macro AUROC >= 0.90; s/epoch per model -> grid cost vs 48 h, cuts; 10 s vs windows |
| 4 | M7, M8 (queue R5 XAI subsets) | — |
| 5 | M9 | G3: core battery on probe_val for >= 5 methods + controls; else cut to saliency, ixg, ig, gradcam1d, occlusion |
| 6 | M10 (queue Tier 1) | G4: every rubric row below has a validation artefact; else skip Tier 1, M14 on day 7 |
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
### M0 — Repository bootstrap and environment (2026-11-22 Windows, closed 2026-11-23 on WSL2) — status: done (CI green pending the push of this commit)
- What changed:
  - Environment moved to WSL2 Ubuntu 22.04: `uv sync --frozen` (uv 0.13.9, user pip install), Python 3.12.11, torch 2.15.0+cpu / torchvision 0.29.1+cpu; uv.lock unchanged (`uv lock --check` OK).
  - `.gitignore` `data/` -> `/data/` (it ignored `tests/data/` and would ignore `src/ecgxai/data/`); added `tests/data/.gitkeep` (fixes `make test` and CI run 45087728412).
  - D-007 applied (D-008): SPEC §0, §1, §5, §6, §11.1, §11.5; MILESTONES (CPU queue, M5 cost estimate + cut rule, M6, M8, M10); CLAUDE.md, README, run-experiment skill, PROGRESS plan.
  - docs/PREREGISTRATION.md: clarifying patch applied by the human before any result (D-009).
  - `.claude/rules/figures.md` + docs/FIGURES.md: Okabe-Ito categorical, cividis/viridis sequential, PuOr signed, never red vs green.
  - pyproject.toml: stale GPU-server comment removed.
  - GitHub repo made private (to be made public before M16 for Pages).
- Key numbers (state the split: val_a / probe_val / probe_test / final): none (no data yet). Hook tests: 8/8 expected exit codes.
- Decisions (and why) -> also in docs/decisions.md: D-006 (env: WSL2, uv, CPU index; native Windows dropped for hooks and access-violation warnings); D-008 (grid: R1 resnet1d_wang s0-4, R3 xresnet1d50 s0-2, R5 16 ROAR runs incl. own k=8, max 30 epochs OneCycle, patience 8 from epoch 12, R4 15 epochs last checkpoint, 48 CPU-hour budget and cut order); D-009 (prereg clarification).
- Deviations from SPEC or PREREGISTRATION: R4 exempt from early stopping (must fit shuffled labels for P1.4/P2.2); P8.2 KAR row reported as "identical by construction (control), not evidence", P8.2 tested on ROAR only.
- Subagent verdicts (spec-reviewer / leakage-auditor / xai-critic): spec-reviewer: no blocking gaps; 7 should-fix items, all resolved (2 mechanical fixes; 6 design points decided by the human as a-f in D-008).
- Open issues: CI must be confirmed green after pushing this commit (`gh run list`). "Hook payload fields" row in decisions.md still unverified against a real harness payload. Hooks run with system python3 3.10 (stdlib only).
- Next step + kickoff prompt: M1 (kickoff prompt in docs/MILESTONES.md).

### M1 — Data download and day-1 data checks (2026-11-23) — status: done
- What changed:
  - `scripts/download_data.sh`: physionet-open S3 mirror, pinned SHA256SUMS.txt hashes, filtered subset, parallel curl,
    resumable, re-fetch of failed files, read-only on success (D-010).
  - `src/ecgxai/leads.py` (LEADS, LIMB, INDEPENDENT, DERIVED, derive_limb, limb_residual_uv);
    `src/ecgxai/data/__init__.py` (RAW paths, `lead_permutation` by case-insensitive name, `read_raw_record`).
  - `scripts/data_checks.py` -> results/checks/data_checks.json (+ unig_missingness.csv).
  - tests/unit/test_leads_basic.py (float64), tests/data/test_lead_order.py (skip only if data/raw absent).
  - tests/conftest.py: `data` marker check fixed (it skipped every test under tests/data/ by directory name).
  - docs/decisions.md day-1 rows + D-010; SPEC §2.1 PTB-XL+ file names.
- Key numbers (raw data, folds 1-8 unless stated): SHA256 OK 43 602 (PTB-XL) + 283 338 (PTB-XL+) files;
  sig_name identical 100/100; sex 0 = 52.08 % -> male; limb identities hold (pooled RMS III 4.36 µV, p99 1.0 µV,
  16 records RMS > 20 µV, max 275 µV); 100-record test p99 |III-(II-I)| <= 20 µV passes; ECGDeli 500 Hz, events in
  aux_note, 21 795/21 799 records; 23 subclasses, ASMI in AMI.
- Verification: `make data && make checks && cat results/checks/data_checks.json && uv run pytest tests/unit/test_leads_basic.py tests/data/test_lead_order.py -q`
  -> exit 0, 20 passed (full output logs/m1_verification.log); `make lint && make test`: all checks passed, 28 passed.
- Subagent verdicts: spec-reviewer: no blocking gaps, 2 nits fixed (dirty flag in meta; per-record RMS through
  `limb_residual_uv`). leakage-auditor: clean; 2 should-fix fixed (unig missingness and quality-text stats restricted
  to folds 1-8), 2 nits (docstring fixed; M2 must use `make_splits`, not `strat_fold` filters).
- Decisions -> docs/decisions.md: D-010. ECGDeli `global` file equals the median of the 12 per-lead files within
  0.5 samples at 500 Hz (5 records checked) -> M2 uses it as the per-beat consensus (to confirm on more records in M2).
- Deviations from SPEC or PREREGISTRATION: none.
- Open issues (human decision needed):
  - **LAFB target (blocks writing results/probe_ids.json in M2)**: SPEC §2.3 LOCALISATION_SUBCLASSES and
    docs/CLINICAL_MASKS.md use `LAFB`, but PTB-XL has no such subclass; the subclass is `LAFB/LPFB`
    (codes LAFB 1 298 + LPFB 141 records in folds 1-8; fold 9: 163 + 18). The mask cell (limb x QRS) is the same for
    both. Options: (a) keep the subclass `LAFB/LPFB` as the target and rename it in SPEC/CLINICAL_MASKS (simplest,
    ~10 % LPFB positives whose axis criterion is the opposite of the LAFB row's reference text); (b) use the SCP code
    `LAFB` alone as target for that slot (clinically matches the mask text; departs from "subclass" targets);
    (c) drop the slot (5 localisation subclasses). Recommendation: (b). Until decided, M2 builds everything except
    probe_ids.json.
  - 16 train records violate the limb identities (RMS > 20 µV); informational (delta propagation, D-002); candidate
    quality flag, not added (would change SPEC quality_flags).

### M? — <title> (date) — status: done | partial (reason)
- What changed:
- Key numbers (state the split: val_a / probe_val / probe_test / final):
- Decisions (and why) -> also in docs/decisions.md:
- Deviations from SPEC or PREREGISTRATION:
- Subagent verdicts (spec-reviewer / leakage-auditor / xai-critic):
- Open issues:
- Next step + kickoff prompt: M?+1

## Running jobs
| run_id | grid | config | seed | started | host | status |
|---|---|---|---|---|---|---|

## Artefacts
- probe_ids.json sha256:
- configs/prereg.yaml commit:
- configs/clinical_masks.yaml commit:
- results/main_run.txt:
- frozen_models.yaml:
- Checkpoint backup location:
- uv.lock sha256 (M0): fef7991a60673d077b1eb3998f2305488dded7236ff2a98f97e9362b88f4617b

## Parking lot (ideas out of scope for the current milestone)
-
