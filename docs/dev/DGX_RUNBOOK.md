# DGX runbook (D-035) — what the human does, in order

Claude has no access to the DGX. Everything below is typed by the human in the DGX code-server terminal, except the
WSL steps at the start and the end. Nothing here touches fold 10 (`probe_test*`, the final evaluation) or M14.

## 0. In WSL (done by Claude): uploads
`<WINDOWS_DOWNLOADS>/ecgxai-dgx\` holds:
| File | Needed | Content |
|---|---|---|
| `bootstrap.sh` | always | copy of scripts/dgx/bootstrap.sh (it must exist on the DGX before the repo does) |
| `SHA.txt` | always | the commit to run |
| `ckpt.tar.gz` | always | R1 s0, R1 s1, R3 s0, R2 s0, R4 s0 (sha 597f401), the frozen results/probe_ids.json, results/main_run.txt, results/xai/_train_stats.npz, with a sha256 manifest |
| `code.tar.gz` | only if the DGX cannot reach GitHub | `git archive` of SHA (no data, results, checkpoints or credentials) |
| `cache.tar` | only if the DGX cannot reach PhysioNet | data/processed + the two PTB-XL CSVs, checked against configs/kaggle/cache_manifest.sha256 |

## DGX facts (human, 2026-11-24 20:32)
NVIDIA H200 MIG slice (1g, 16 GiB, 16 SMs), driver 580.196.07, CUDA 13.0 (-> PyTorch index cu130); PyPI, physionet.org
and github.com reachable; tmux, uv, gh, git, python3 present; work directory <DGX_HOME>/XAI (11 TB free). Paths below use it:
uploads in `<DGX_HOME>/XAI/ecgxai-upload`, repo in `<DGX_HOME>/XAI/ecg-xai-audit`.

## 1. GitHub token (only if the DGX reaches GitHub)
GitHub -> Settings -> Developer settings -> Personal access tokens -> Fine-grained tokens -> Generate new token:
repository access "Only select repositories" = `enriquerodriguezcamacho/ecg-xai-audit`; permissions: Contents =
Read-only (Metadata read-only is added automatically); expiration 7 days. Copy it once; it is typed at the prompt of
bootstrap.sh (hidden), never written to a file, and the cloned repo's remote URL carries no token. Revoke it when the
DGX work is done.

## 2. On the DGX: upload and bootstrap
1. In code-server, create `<DGX_HOME>/XAI/ecgxai-upload/` and drag in `bootstrap.sh`, `SHA.txt`, `ckpt.tar.gz` (and `code.tar.gz`
   / `cache.tar` only for the plan-B cases above).
2. Terminal:
   ```bash
   nvidia-smi                                    # paste the output to Claude
   curl -sI https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/RECORDS | head -1   # the download mirror itself
   cd <DGX_HOME>/XAI/ecgxai-upload && SHA=$(cat SHA.txt) UPLOAD=<DGX_HOME>/XAI/ecgxai-upload REPO_DIR=<DGX_HOME>/XAI/ecg-xai-audit bash bootstrap.sh
   ```
   bootstrap.sh is idempotent (re-run it after any failure). It clones the repo at SHA (or unpacks code.tar.gz),
   creates the venv from uv.lock, installs torch CUDA wheels for the driver's CUDA (2.15.0 if available, else the
   highest available version, logged), unpacks and verifies ckpt.tar.gz, then downloads PTB-XL + PTB-XL+ and rebuilds
   the cache (or unpacks cache.tar) and checks it against the manifest. It prints `torch: {...}` with the GPU.

## 3. Run everything
```bash
cd <DGX_HOME>/XAI/ecg-xai-audit && bash scripts/dgx/launch.sh       # tmux session "dgx" (nohup if tmux is missing)
tail -f logs/dgx_run_all.log                           # progress (Ctrl-C stops tail only)
ls results/dgx_stages                                  # smoke.done, r4b.done, xai.done, battery.done
```
Stages: (a) CUDA equivalence tests + 5-pair XAI + 5-pair battery without checkpoints and with a cut-and-resume — the
two must be identical, else the run stops; (b) R4b training; (c) make xai on cuda (R1 s0, R1 s1, R3 s0 on probe_val;
R2 s0 on probe_val_sub); (d) core battery (checkpointed) + exploratory label randomisation against R4b. Every stage
is skipped when done and resumes from checkpoints, so if the session ends just run `bash scripts/dgx/launch.sh` again
in a new session. Rough GPU time: (a) 10-20 min, (b) about 1 h, (c) 20-60 min, (d) 1-3 h (to be measured).

## 4. Download
`<DGX_HOME>/XAI/ecg-xai-audit/results_dgx.tar.gz` is rebuilt after every stage (cumulative: maps, battery, R4b run, stage markers,
environment, logs). In code-server: Explorer -> right-click `results_dgx.tar.gz` -> Download, into
`<WINDOWS_DOWNLOADS>/`. It can be downloaded after any stage.

## 5. Import in WSL (Claude, when told the path)
- `tar -tzf` integrity check; extract into a fresh `results/dgx_inbox/<date>/`; check every output's `runtime`
  (device cuda, sha, torch, GPU).
- The laptop's CPU store `results/xai/` is renamed `results/xai_cpu/` (backup and reproducibility check, D-035); the
  GPU store becomes `results/xai/` (official); the battery goes to `results/xai_eval/`; R4b is imported with
  `scripts/kaggle/import_runs.py --sha <SHA>` (expects device cuda) and re-evaluated on CPU with `reeval_runs.py`.
- CPU vs GPU comparison with the D-035 tolerances, then the D-030 IG-baseline selection, `make global` and KAR.
