---
paths:
  - "src/ecgxai/eval/**/*.py"
  - "src/ecgxai/xai_eval/**/*.py"
  - "src/ecgxai/interventions/**/*.py"
  - "scripts/run_xai_eval.py"
  - "scripts/make_tables.py"
  - "scripts/final_eval.py"
---
# Evaluation and statistics rules
- Thresholds and pass rules come only from `configs/prereg.yaml` (copy of docs/PREREGISTRATION.md); never hard-code or tune them.
- Metrics return per-sample (or per-class) arrays; aggregation is separate.
- Confidence intervals: patient-level bootstrap, 1000 resamples, seed 0; paired comparisons reuse the same indices.
- Report median, IQR, skewness and kurtosis for per-sample XAI metrics, plus the worst class.
- Every XAI metric table includes the `random`, `input` and `edge` controls.
- Deletion/insertion: always report the random-ranking floor and the per-strategy informativeness flag (P3.2).
- Multiple per-class tests: Holm correction. State n for every number.
- A failed criterion is reported as failed; write "inconclusive" only where PREREGISTRATION defines it.
- Never tune anything on numbers computed from fold 10.
