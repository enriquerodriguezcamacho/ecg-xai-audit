#!/usr/bin/env bash
# DGX set-up (D-035), idempotent. Run from the directory where the uploads are (default ~/ecgxai-upload):
#   bash bootstrap.sh            # or: UPLOAD=/path/to/uploads REPO_DIR=~/ecg-xai-audit SHA=<sha> bash bootstrap.sh
# Steps: (a) code at SHA: git clone of the private repo with a fine-grained read-only token typed interactively
# (never written to disk; the remote URL carries no token), or plan B: unpack code.tar.gz; (b) uv + venv from uv.lock,
# then torch CUDA wheels for the driver's CUDA version (2.15.0 if it exists, else the highest available, logged);
# (c) unpack ckpt.tar.gz (checkpoints, frozen probe sets, train-stats cache) and verify it against its manifest;
# (d) PTB-XL / PTB-XL+ from PhysioNet with the repo's SHA256-checked script and the cache rebuilt, which must match
# configs/kaggle/cache_manifest.sha256 — or plan B: unpack cache.tar uploaded from WSL.
set -euo pipefail
UPLOAD="${UPLOAD:-$HOME/ecgxai-upload}"
REPO_DIR="${REPO_DIR:-$HOME/ecg-xai-audit}"
REPO_URL="https://github.com/enriquerodriguezcamacho/ecg-xai-audit.git"
SHA="${SHA:?set SHA to the commit to run (given in docs/dev/DGX_RUNBOOK.md)}"
log() { echo "[bootstrap] $(date -Iseconds) $*"; }

# ---- (a) code ----
if [[ -d "$REPO_DIR/.git" ]] && git -C "$REPO_DIR" cat-file -e "$SHA^{commit}" 2>/dev/null; then
  log "repo present with $SHA"
elif curl -fsS -o /dev/null --max-time 10 https://github.com || [[ ! -f "$UPLOAD/code.tar.gz" ]]; then
  log "cloning / fetching $REPO_URL (fine-grained token: this repo only, Contents read-only)"
  read -rsp "GitHub token (input hidden, not stored): " GIT_TOKEN; echo
  export GIT_TOKEN
  ASKPASS="$(mktemp)"; trap 'rm -f "$ASKPASS"; unset GIT_TOKEN' EXIT
  printf '#!/bin/sh\ncase "$1" in Username*) echo x-access-token ;; *) echo "$GIT_TOKEN" ;; esac\n' > "$ASKPASS"
  chmod 700 "$ASKPASS"
  if [[ -d "$REPO_DIR/.git" ]]; then
    GIT_ASKPASS="$ASKPASS" git -C "$REPO_DIR" -c credential.helper= fetch origin
  else
    GIT_ASKPASS="$ASKPASS" git -c credential.helper= clone "$REPO_URL" "$REPO_DIR"
  fi
  rm -f "$ASKPASS"; unset GIT_TOKEN; trap - EXIT
else
  log "plan B: no GitHub access; unpacking $UPLOAD/code.tar.gz"
  if [[ ! -f "$REPO_DIR/CODE_SHA" ]]; then
    TMPX="$(mktemp -d)"; tar -xzf "$UPLOAD/code.tar.gz" -C "$TMPX"
    mkdir -p "$(dirname "$REPO_DIR")"; mv "$TMPX/code" "$REPO_DIR"; rmdir "$TMPX"
  fi
fi
cd "$REPO_DIR"
if [[ -d .git ]]; then
  git checkout -q "$SHA"; [[ -z "$(git status --porcelain --untracked-files=no)" ]] || { log "dirty tree"; exit 1; }
  git remote get-url origin | grep -q '@' && { log "remote URL contains credentials: refusing"; exit 1; }
else
  [[ "$(cat CODE_SHA)" == "$SHA"* ]] || { log "CODE_SHA $(cat CODE_SHA) != $SHA"; exit 1; }
  echo "export ECGXAI_GIT_SHA=$(cat CODE_SHA)" > .dgx_env   # run_all.sh sources it (code without .git, D-022)
fi
log "code at $SHA in $REPO_DIR"

# ---- (b) environment ----
command -v uv >/dev/null || python3 -m pip install --user -q uv
export PATH="$HOME/.local/bin:$PATH"
uv sync --frozen -q
CUDA_DRV="$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\)\.\([0-9]*\).*/\1\2/p' | head -1)"
[[ -n "$CUDA_DRV" ]] || { log "nvidia-smi gave no CUDA version"; exit 1; }
TORCH_OK=$(.venv/bin/python -c "import torch; print(int(torch.cuda.is_available()))" 2>/dev/null || echo 0)
if [[ "$TORCH_OK" != 1 ]]; then
  for cu in 130 129 128 126 124; do
    (( cu <= CUDA_DRV )) || continue
    IDX="https://download.pytorch.org/whl/cu$cu"
    if uv pip install -q --python .venv/bin/python --reinstall "torch==2.15.0" torchvision --index-url "$IDX"; then
      log "torch 2.15.0 from cu$cu"; break
    fi
    log "torch 2.15.0 not on cu$cu; installing the highest available torch there (logged deviation, D-035)"
    if uv pip install -q --python .venv/bin/python --reinstall "torch<2.16" torchvision --index-url "$IDX"; then break; fi
  done
fi
.venv/bin/python - <<'PY'
import json, torch
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
info = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)}
print("[bootstrap] torch:", json.dumps(info))
PY

# ---- (c) checkpoints, frozen probe sets, train stats (before the data, so no probe file is ever rebuilt) ----
if [[ -f "$UPLOAD/ckpt.tar.gz" ]]; then
  tar -xzf "$UPLOAD/ckpt.tar.gz" -C . --skip-old-files
  sha256sum -c --quiet results/ckpt_manifest.sha256 || { log "ckpt.tar.gz contents do not match its manifest"; exit 1; }
  log "checkpoints and probe sets verified"
else
  log "ckpt.tar.gz not found in $UPLOAD"; exit 1
fi
# ---- (d) data ----
MAN=configs/kaggle/cache_manifest.sha256
if (cd data && sha256sum -c --quiet "../$MAN") 2>/dev/null; then
  log "cache present and matches the manifest"
elif [[ -f "$UPLOAD/cache.tar" ]]; then
  log "plan B: unpacking $UPLOAD/cache.tar (uploaded from WSL)"
  tar -xf "$UPLOAD/cache.tar" -C .
  (cd data && sha256sum -c --quiet "../$MAN") || { log "uploaded cache does not match the manifest"; exit 1; }
else
  log "downloading PTB-XL + PTB-XL+ (SHA256-checked) and rebuilding the cache"
  bash scripts/download_data.sh
  .venv/bin/python scripts/make_cache.py
  [[ -f results/probe_ids.json ]] || { log "results/probe_ids.json missing (it comes from ckpt.tar.gz)"; exit 1; }
  (cd data && sha256sum -c --quiet "../$MAN") || { log "rebuilt cache differs from the manifest: use plan B (cache.tar)"; exit 1; }
fi

log "done; next: bash scripts/dgx/launch.sh"
