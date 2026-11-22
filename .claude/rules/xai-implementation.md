---
paths:
  - "src/ecgxai/xai/**/*.py"
  - "src/ecgxai/xai_eval/**/*.py"
  - "src/ecgxai/perturb.py"
  - "src/ecgxai/leads.py"
  - "scripts/run_xai*.py"
---
# XAI implementation rules
- Signature: `(model, x: Tensor[N,12,T] in mV, targets: Tensor[N]) -> Explanation`; explain logits; `model.eval()`.
- Every Explanation carries `group_time` (N, 7, T) built with `ecgxai.leads.aggregate_groups` and the method's `kind`
  (contribution: signed sum; sensitivity: norm of `independent_grad`; temporal: Grad-CAM, no lead axis).
- Perturbations (occlusion, deletion, Shapley players, PFI, KAR, smoothing noise) go through `ecgxai.perturb` or
  `ecgxai.data.electrode_noise`; never edit, zero, permute or add noise to a subset of limb leads directly.
- After any new perturbation code, assert `limb_residual_uv(x_perturbed)` equals `limb_residual_uv(x)` in a test.
- IG baselines must satisfy the limb identities (assert); return and check the convergence delta (P3.6).
- Lead indices come from `ecgxai.leads`; never write numeric lead indices.
- Cache attributions with `AttributionStore`; evaluation code reads the store (randomisation and robustness recompute by design).
- Parameters come from SPEC §8.2 or docs/decisions.md; any value tuned on probe_val is recorded there.
- Cite the source paper (and repo + license if adapted) in the module docstring.
