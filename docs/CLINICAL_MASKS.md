# Clinical lead x wave masks for localisation (plausibility) — ecg-xai-audit

Used by `ecgxai.xai_eval.localization.clinical_mask` on the subclass model (R2) and the `probe_*_sub` sets.
In M9 the YAML block at the end is copied verbatim into `configs/clinical_masks.yaml` (hook-frozen after creation).
Subclass names and whether ASMI is part of AMI are checked in M1 (`results/checks/data_checks.json`, key `subclasses`);
edit this file (human) before M9 if they differ.

## Conventions
- Masks are boolean (7, T) maps over lead groups `limb, V1..V6` x time. Limb leads III, aVR, aVL, aVF are linear
  combinations of I and II (Wagner et al. 2024), so any criterion naming a limb lead uses the whole `limb` group; the
  specific leads are listed for reference only. Consequence: IMI and LAFB share the same lead component and differ
  only in their wave component; localisation cannot test "inferior vs high-lateral" within the limb plane.
- Waves come from `data/processed/segments.npz`: `P, PR, QRS, ST, T, TP` (disjoint) and sub-windows `QRS_onset`
  (first 40 ms of QRS), `QRS_early` (QRS onset to R peak), `QRS_terminal` (last 40 ms of QRS). ECGDeli fiducials are an
  algorithmic reference segmentation, not manual annotation; fallback R-relative windows are in docs/SPEC.md §2.3.
- Metrics: relevance mass, relevance rank, coverage ratio (docs/SPEC.md §9); pass rule P6 in docs/PREREGISTRATION.md.
- PTB-XL MI labels are mostly established (Q-wave) infarction statements, so MI masks target QRS onset rather than
  acute ST elevation.

## Table
| Subclass | Criterion leads (reference) | Mask groups | Mask waves | Source | Prior PTB-XL attribution evidence |
|---|---|---|---|---|---|
| IMI | II, III, aVF (reciprocal I, aVL) | limb | QRS_onset | Fourth UDMI (Thygesen et al. 2018); AHA/ACCF/HRS Part VI (Wagner GS et al. 2009) | Q peak / early Q in aVL, II, aVF, III (Wagner et al. 2024) |
| AMI (incl. ASMI if M1 confirms) | V1-V4 | V1, V2, V3, V4 | QRS_early | Fourth UDMI (Q/QS in V2-V3); AHA Part VI | V1-V2, QRS onset to R peak (Wagner et al. 2024) |
| CLBBB | I, aVL, V5, V6 (broad notched R); V1-V3 (deep QS/rS) | limb, V1, V2, V3, V5, V6 | QRS, ST, T | AHA/ACCF/HRS Part III (Surawicz et al. 2009): QRS >= 120 ms, R peak time > 60 ms V5-V6, discordant ST-T | V1, mainly R peak (Wagner et al. 2024) |
| CRBBB | V1, V2 (rsR'); I, V6 (wide S) | limb, V1, V2, V6 | QRS_terminal | AHA Part III: QRS >= 120 ms, terminal R' in V1, S > 40 ms in I and V6 | not reported |
| LVH | V1, V2 (deep S), V5, V6 (tall R), aVL (R), V3 (Cornell) | limb, V1, V2, V3, V5, V6 | QRS (+ ST, T in V5, V6) | Sokolow-Lyon, Cornell, Romhilt-Estes (MSD Manual; AHA Part V) | R peaks V5, V1, V6 and V1 ST segment (Wagner et al. 2024) |
| LAFB | aVL (qR), I, II, III, aVF (axis -45 to -90 deg) | limb | QRS | AHA Part III: axis, qR in aVL, R peak time aVL >= 45 ms, QRS < 120 ms | not reported |

Sources: Fourth Universal Definition of MI, Circulation 2018;138:e618-e651; AHA/ACCF/HRS Recommendations Part III
(Circulation 2009;119:e235-e240) and Part VI (Circulation 2009;119:e262-e270); MSD Manual LVH criteria table;
Wagner P, Mehari T, Haverkamp W, Strodthoff N, Computers in Biology and Medicine 2024 (arXiv 2305.17043).

## Machine copy (copy verbatim to configs/clinical_masks.yaml in M9)
```yaml
version: 1
groups: [limb, V1, V2, V3, V4, V5, V6]
masks:
  IMI:   {cells: [{groups: [limb], waves: [QRS_onset]}]}
  AMI:   {cells: [{groups: [V1, V2, V3, V4], waves: [QRS_early]}]}
  CLBBB: {cells: [{groups: [limb, V1, V2, V3, V5, V6], waves: [QRS, ST, T]}]}
  CRBBB: {cells: [{groups: [limb, V1, V2, V6], waves: [QRS_terminal]}]}
  LVH:   {cells: [{groups: [limb, V1, V2, V3, V5, V6], waves: [QRS]}, {groups: [V5, V6], waves: [ST, T]}]}
  LAFB:  {cells: [{groups: [limb], waves: [QRS]}]}
```
