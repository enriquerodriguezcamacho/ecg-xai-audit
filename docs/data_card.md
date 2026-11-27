# Data card: PTB-XL 1.0.3 and PTB-XL+ 1.0.1 as used in ecg-xai-audit

## Sources and licence

PTB-XL 1.0.3 (Wagner et al., PhysioNet 2022, https://doi.org/10.13026/kfzx-aw45; Scientific Data 2020) and PTB-XL+
1.0.1 (Strodthoff et al., PhysioNet 2023, https://doi.org/10.13026/g6h6-7g88; Scientific Data 2023), both under CC BY
4.0. Both were downloaded with SHA256 verification against pinned checksums (D-010), and data/raw is never written to.
The derived cache in data/processed (21 799 records x 12 leads x 1 000 samples at 100 Hz in mV, plus metadata and wave
segments) has its own sha256 manifest, configs/kaggle/cache_manifest.sha256, which every machine that trained or
evaluated a model checked before use.

## What is in it

21 799 ten-second 12-lead ECGs from 18 869 patients. I drop the 411 records without a superdiagnostic label. Over all
records the superclass counts are NORM 9 514, MI 5 469, STTC 5 235, CD 4 898 and HYP 2 649, and a record can carry
several. Sex is coded 0 = male (52.1 %) and 1 = female, which I measured rather than assumed; an age of 300 means 90 or
older and is mapped to 90. The lead order is I, II, III, aVR, aVL, aVF, V1-V6. III, aVR, aVL and aVF are linear
combinations of I and II, and the stored signals respect those identities up to storage quantisation (16 training
records deviate by more than 20 µV RMS).

## Splits

The splits are fixed and patient-disjoint. Folds 1-8 (17 084 records) train the models. Fold 9 is split by patient
into val_a (1 076; model selection, thresholds, temperature and every explanation choice) and val_b (1 070; conformal
calibration only). Fold 10 (2 158) is the test set and is used once, after the freeze. The probe sets for explanations
were drawn before any explanation existed and are frozen in results/probe_ids.json. In val_a there are 527 women and
549 men, and 142, 341, 461 and 132 patients in the age bins under 40, 40-59, 60-79 and 80 and above; the fold-10
counts are reported with the final tables [FINAL].

## Annotations and their limits

The diagnostic statements come with likelihoods. Some were produced by automatic interpretation and later validated
by cardiologists, so there is label noise. The localisation target LAFB uses the SCP code LAFB alone (D-016). Wave
segments come from ECGDeli fiducials in PTB-XL+, an algorithmic reference rather than manual annotation, with fixed
fallback windows for 12.0 % of beats (D-011). The quality flags I use (baseline drift, static noise, burst noise,
electrode problems, pacemaker) are parsed from free-text fields and are sparse: in val_a only 2 records are paced
and 27 have burst noise.

## Biases and risks

One archive (PTB, Berlin), recordings from 1989 to 1996 at several sites (the `site` column of ptbxl_database.csv) on a few Schiller device models (the `device` column). Nothing here says how the model behaves on
wearables, other hospitals or other populations. The data are used for research and teaching only; I made no attempt
at re-identification, and the only redistributed copy is a private derived cache used for training, with licence and
citations attached.
