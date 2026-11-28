---
name: run-experiment
description: Launch a training run or a grid (R1..R10) on the laptop CPU (WSL2) from YAML configs, with pre-flight checks, a detached tmux session, logging and output verification. Use when the user asks to train, retrain or launch configs.
disable-model-invocation: true
argument-hint: "[config path or grid id R1..R10] [seeds]"
---
# Run an experiment

Arguments: $ARGUMENTS

1. Pre-flight (all must pass; show the output):
   - `git status --porcelain` is empty (commit first; the run_id embeds the git sha).
   - `uv run python -m ecgxai.config validate <config>` succeeds for every config.
   - `make test` passes.
   - CPU is free: `tmux ls` shows no other training session, `nproc` and `free -h` printed (record host and cores).
   - The run is in the M5 cost estimate and was not cut by the M5 cut rule (docs/decisions.md).
2. Dry run: `uv run python scripts/train.py --config <config> --seed <s> --device cpu --dry-run` (one batch; prints run_id and output dir).
3. Launch detached so it survives disconnects:
   `tmux new -d -s <run_id> "uv run python scripts/train.py --config <config> --seed <s> --device cpu 2>&1 | tee logs/<run_id>.log"`
   For a grid: `make grid GRID=<id>` (sequential CPU queue, one run at a time; order as in docs/MILESTONES.md).
4. Record in docs/dev/PROGRESS.md under "Running jobs": run_id, grid, config, seed, start time, host. Do not wait for the job.
5. When finished (next session): `uv run python scripts/check_runs.py --run <run_id>` (checks model.safetensors,
   normalizer.json, history.csv, preds_val_a.npz, metrics_val.json). Paste the output and update the status.
6. Copy finished checkpoints to the backup location listed in docs/dev/PROGRESS.md.
7. Never evaluate on fold 10 here.
