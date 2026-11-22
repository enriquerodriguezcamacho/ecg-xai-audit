---
name: run-experiment
description: Launch a training run or a grid (R1..R10) on the GPU server from YAML configs, with pre-flight checks, a detached tmux session, logging and output verification. Use when the user asks to train, retrain or launch configs.
disable-model-invocation: true
argument-hint: "[config path or grid id R1..R10] [seeds]"
---
# Run an experiment

Arguments: $ARGUMENTS

1. Pre-flight (all must pass; show the output):
   - `git status --porcelain` is empty (commit first; the run_id embeds the git sha).
   - `uv run python -m ecgxai.config validate <config>` succeeds for every config.
   - `make test` passes.
   - `nvidia-smi` shows a free GPU (record the model).
2. Dry run: `uv run python scripts/train.py --config <config> --seed <s> --dry-run` (one batch; prints run_id and output dir).
3. Launch detached so it survives disconnects:
   `tmux new -d -s <run_id> "uv run python scripts/train.py --config <config> --seed <s> 2>&1 | tee logs/<run_id>.log"`
   For a grid: `make grid GRID=<id>` (sequential queue on one GPU; order as in docs/MILESTONES.md).
4. Record in PROGRESS.md under "Running jobs": run_id, grid, config, seed, start time, GPU. Do not wait for the job.
5. When finished (next session): `uv run python scripts/check_runs.py --run <run_id>` (checks model.safetensors,
   normalizer.json, history.csv, preds_val_a.npz, metrics_val.json). Paste the output and update the status.
6. Copy finished checkpoints to the backup location listed in PROGRESS.md.
7. Never evaluate on fold 10 here.
