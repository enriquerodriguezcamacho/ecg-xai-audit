---
name: xai-sanity-battery
description: Run the standard correctness and sanity checks on a new or changed explainer (shapes, kind, physical consistency of perturbations, completeness, controls, amplitude tracking, MPRT, random logit). Use after adding or modifying any explainer.
argument-hint: "[method name] [run_id]"
---
# XAI sanity battery

Method and run: $ARGUMENTS

1. Unit checks: `uv run pytest tests/unit -q -k <method>` (Explanation shapes native and (N,7,T) group_time, finite
   values, model in eval mode, deterministic on CPU, correct `kind`).
2. Physical consistency: if the method perturbs inputs, check on 5 probe_val records that every perturbed input has
   the same `limb_residual_uv` as the original (print the max difference).
3. Completeness (path methods with completeness only, e.g. IG): abs(sum(attr) - (f(x) - f(b))) / abs(f(x) - f(b)) < 0.01
   on 20 probe_val samples. TIMING is not complete by construction: report the gap, do not fail it.
4. Controls: Spearman of abs(group_time) with the `input` and `edge` controls on the same samples; flag if > 0.8.
5. Amplitude tracking (P4.2): median `amplitude_tracking` on 20 samples; flag if > 0.6.
6. If `scripts/run_xai_eval.py` exists (M9+): cascading MPRT and random logit on 20 samples:
   `uv run python scripts/run_xai_eval.py --split probe_val --suite core --methods <method> --only mprt,random_logit --n 20`.
   Before M9, write "skipped (needs M9)".
7. Summarise in a table (check, value, threshold from configs/prereg.yaml or this skill, pass / fail / skipped) and
   append it to docs/dev/PROGRESS.md under the current milestone. A failure is a finding to report, not something to tune away.
