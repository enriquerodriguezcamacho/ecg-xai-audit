# Data card — PTB-XL 1.0.3 and PTB-XL+ 1.0.1 as used in ecg-xai-audit (DRAFT)

## Sources and licence
- PTB-XL 1.0.3 (Wagner et al. 2022, PhysioNet, https://doi.org/10.13026/kfzx-aw45; Wagner et al., Scientific Data 2020)
  and PTB-XL+ 1.0.1 (Strodthoff et al. 2023, PhysioNet, https://doi.org/10.13026/g6h6-7g88; Scientific Data 2023);
  both CC BY 4.0. Downloaded with SHA256 verification against the pinned SHA256SUMS (D-010); data/raw is read-only.
- Derived cache (data/processed): 21 799 records x 12 leads x 1 000 samples (100 Hz, mV), metadata, wave segments;
  sha256 manifest configs/kaggle/cache_manifest.sha256 (also used to verify the private Kaggle copy, D-020).

## Composition
- 21 799 10-second 12-lead ECGs from 18 869 patients; 411 records without a superdiagnostic label are dropped.
  Superclass counts (all records, before the drop): NORM 9 514, MI 5 469, STTC 5 235, CD 4 898, HYP 2 649.
- Sex coded 0 = male (52.1 %), 1 = female (measured in M1); age 300 means >= 90 and is mapped to 90.
- Lead order I, II, III, aVR, aVL, aVF, V1-V6 (measured); III, aVR, aVL, aVF are linear combinations of I and II
  (identities hold within storage quantisation; 16 training records deviate by > 20 µV RMS).

## Splits (fixed, patient-disjoint)
- train = folds 1-8 (17 084); fold 9 split by patient into val_a (1 076; development: selection, thresholds,
  temperature, XAI choices) and val_b (1 070; conformal calibration only); test = fold 10 (2 158), used once after the
  freeze. Probe sets for explanations frozen in results/probe_ids.json (sha256 in PROGRESS.md).

## Annotations and their limits
- Diagnostic statements with likelihoods, partly from automatic interpretation and validated by cardiologists; label
  noise is expected. Localisation target LAFB uses the SCP code LAFB alone (D-016).
- Wave segments from ECGDeli fiducials (PTB-XL+): an algorithmic reference, not manual annotation; fallback windows for
  12.0 % of beats (D-011).
- Quality flags (noise, baseline drift, static, burst, electrode problems, pacemaker) parsed from free-text fields.

## Known biases and risks
- Single centre (PTB, Berlin), recordings 1989-1996, one device family; not representative of wearables or other
  populations. Subgroup sizes by sex and age bin: [TBD-FINAL] (T4).
- Use restricted to research and teaching; no re-identification attempts; data redistributed only as a private derived
  copy for training (Kaggle), with licence and citations attached.
