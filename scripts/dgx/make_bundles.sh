#!/usr/bin/env bash
# Build the DGX uploads (D-035) in OUT (default $WINDOWS_DOWNLOADS/ecgxai-dgx, outside the repo):
#   ckpt.tar.gz : results/runs/{R1 s0, R1 s1, R3 s0, R2 s0, R4 s0} (sha 597f401), results/probe_ids.json (frozen),
#                 results/main_run.txt, results/xai/_train_stats.npz, results/ckpt_manifest.sha256
#   code.tar.gz : plan B if the DGX cannot reach GitHub (git archive of SHA; no data, results or credentials)
#   cache.tar   : plan B if the DGX cannot reach PhysioNet (data/processed + the two PTB-XL CSVs of the manifest)
# Usage: bash scripts/dgx/make_bundles.sh <sha> [out_dir]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
SHA="${1:?sha}"; OUT="${2:-${WINDOWS_DOWNLOADS:?set WINDOWS_DOWNLOADS (the Windows Downloads folder seen from WSL) or pass OUT}/ecgxai-dgx}"
mkdir -p "$OUT"
RUNS=(resnet1d_wang_superdiag_s0_597f401 resnet1d_wang_superdiag_s1_597f401 xresnet1d50_superdiag_s0_597f401
      resnet1d_wang_subdiag_s0_597f401 resnet1d_wang_superdiag_shuffled_s0_597f401)
FILES=(results/probe_ids.json results/main_run.txt results/xai/_train_stats.npz)
for r in "${RUNS[@]}"; do
  [[ -f results/runs/$r/metrics_val.json ]] || { echo "missing run $r"; exit 1; }
  while IFS= read -r f; do FILES+=("$f"); done < <(find "results/runs/$r" -type f | sort)
done
sha256sum "${FILES[@]}" > results/ckpt_manifest.sha256
tar -czf "$OUT/ckpt.tar.gz" "${FILES[@]}" results/ckpt_manifest.sha256
uv run python scripts/kaggle/package.py code --sha "$SHA" --user dgx --out "$OUT/_code_tmp" >/dev/null
mv "$OUT/_code_tmp/code.tar.gz" "$OUT/code.tar.gz" && rm -rf "$OUT/_code_tmp"
(cd data && tar -cf "$OUT/cache.tar.tmp" --transform 's,^,data/,' $(awk '{print $2}' ../configs/kaggle/cache_manifest.sha256))
mv "$OUT/cache.tar.tmp" "$OUT/cache.tar"
tar -tzf "$OUT/code.tar.gz" | grep -qE 'kaggle\.json|\.env$|^code/(data|results)/' && { echo "code.tar.gz has forbidden files"; exit 1; }
cp scripts/dgx/bootstrap.sh "$OUT/bootstrap.sh"
echo "$SHA" > "$OUT/SHA.txt"
ls -la "$OUT"
