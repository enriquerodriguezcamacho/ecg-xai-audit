# Figures and tables (IDs used by the make-report-figure skill and scripts/make_figures.py / make_tables.py)

Figures are built only from files in results/ (rule: .claude/rules/figures.md). "Dev" inputs are used until M14;
after the freeze the same functions read the probe_test / results/final versions. Tier = latest tier the figure needs.

| ID | Title | Inputs (results/) | Message | Report section | Tier |
|---|---|---|---|---|---|
| F1 | Audit overview: data, lead groups, wave segments | one record from data/processed (fixed id in code), segments.npz | what the model sees; 7 lead groups x 6 waves; pipeline of the audit | 2 Data and Methods | 0 |
| F2 | Local explanations, course vs frontier, on one AMI and one IMI case | xai/<subdiag run>/*/probe_test_sub.npz | methods disagree on where the evidence is; Grad-CAM has no lead axis | 3 Results | 0 (course) / 1 (frontier) |
| F3 | Global: class-wise group x wave profiles, grouped PFI, glass-box comparison | global/<main>/cohort_profile.npz, pfi.csv, glassbox/region_importance.csv | class-specific profiles; which ones agree with permutation and with the EBM | 3 Results | 0 |
| F4 | Randomisation sanity checks | xai_eval/<main>/mprt.csv, label_random.csv, random_logit.csv | which methods depend on parameters and labels; controls as references | 3 Results | 0 |
| F5 | Faithfulness under four replacement strategies | xai_eval/<main>/deletion_*.csv, insertion_*.csv, random_floor_*.csv | rankings depend on the strategy; improvement over random per method x strategy | 3 Results | 0 (3 strategies) / 1 (infill) |
| F6 | Agreement between methods and stability across seeds at three granularities | xai_eval/agreement.csv, stability.csv | agreement rises with grouping (or not); seed vs method disagreement | 3 Results | 0 |
| F7 | Localisation against clinical lead x wave masks | xai_eval/<subdiag run>/localisation.csv | per-subclass coverage-ratio distributions with CIs; worst case | 3 Results | 0 |
| F8 | Salience vs reliance control | xai_eval/reliance/reliance_table.csv, per-sample csv | maps can mark an artefact the model does not use (rho = 0) | 3 Results | 1 |
| F9 | Robustness and amplitude tracking | xai_eval/<main>/robustness.csv, amplitude.csv | which methods change under realistic noise; which mirror the input amplitude | 3 Results | 1 |
| F10 | Explanation-guided lead reduction | interventions/lead_reduction/table_*.csv | XAI-chosen vs clinical vs random subsets, KAR and ROAR, vs k | 4 Actions and Insights | 0 (KAR) / 1 (ROAR) |
| F11 | Fairness and noise audit before/after | interventions/{fairness,noise}/table_*.csv | gaps by sex/age and by signal quality, and what mitigation changes | 4 Actions and Insights | 0 / 1 |
| F12 | Uncertain cases with supporting evidence | interventions/conformal/*.csv + xai store | what the model is unsure about and which segments support each candidate label | 4 Actions and Insights | 0 |
| T1 | Model performance with CIs and baselines | runs/*/metrics_val.json; final/model_metrics.csv | CNN vs glass-box vs trivial; price of opacity | 3 Results | 0 |
| T2 | Explanation trust scorecard | xai_eval/*, configs/prereg.yaml | methods x checks, pass/fail per docs/PREREGISTRATION.md P9 | 3 Results | 0 |
| T3 | Lead reduction | interventions/lead_reduction | before/after per k | 4 | 0 / 1 |
| T4 | Fairness before/after | interventions/fairness | per-group AUROC, TPR gap, EOD | 4 | 0 / 1 |
| T5 | Noise and pacemaker audit before/after | interventions/noise | clean vs noisy vs paced | 4 | 1 |
| T6 | Calibration and conformal | interventions/conformal | ECE, recall, set size | 4 | 0 |
| G1 | Gallery: about 20 curated test cases | xai store (probe_test*), conformal, examples | correct, wrong, noisy, paced, uncertain cases with 12 leads, maps, neighbours, counterfactual | demo | 1 |

Style for every ECG panel: 12 leads in LEADS order, mV on y, seconds on x, signed attribution as a diverging PuOr
background (purple supports, orange opposes) with symmetric limits per figure (palettes: .claude/rules/figures.md); limb-lead attribution drawn as one shaded band over the
six limb traces (group level); wave segments shaded lightly on the time axis.

## Report outline (max 8 pages, 5-6 recommended; English)
| Section | Pages | Content | Figures / tables |
|---|---|---|---|
| 1 Introduction | 0.6 | question "can a cardiologist trust these explanations?", stakeholders, regulatory frame, contributions | — |
| 2 Data and Methods | 1.4 | PTB-XL splits and probes; models and baselines; methods table (taxonomy); evaluation battery definitions; artefact control; interventions | F1 |
| 3 Results | 2.2 | 3.1 model performance; 3.2 what the model uses; 3.3 do explanations deserve trust; 3.4 salience vs reliance | T1, F2, F3, F4, F5, F6, F7, T2, F8 (F9 if space) |
| 4 Actions and Insights | 1.3 | lead reduction; fairness; noise and pacemaker; uncertainty; domain-insight box for cardiologists | F10, F11, F12, T3-T6 (compact) |
| 5 Discussion | 0.9 | where explanations mislead; stakeholder misinterpretation risks; regulation (MDR, AI Act); limitations; ethics | — |
| References | 0.5 | check whether references count towards the limit | — |
Overflow goes to the README, notebooks and the gallery, never to smaller fonts.
