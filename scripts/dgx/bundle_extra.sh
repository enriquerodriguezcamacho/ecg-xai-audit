#!/usr/bin/env bash
# Cumulative bundle of the DGX queue stages (docs/dev/DGX_QUEUE.md Q1-Q5): results_dgx_extra.tar.gz in the repo root.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
items=()
for p in results/xai results/xai_eval_seeds results/global results/reliance results/dgx_stages; do
  [[ -e $p ]] && items+=("$p")
done
for p in results/xai_eval/*/probe_val/ig_baseline_selection.json configs/train/grid/queues/r5_xai*.* \
         configs/train/grid/resnet1d_wang_superdiag_leads_xai_k*.yaml results/runs/resnet1d_wang_superdiag_leads_xai_k*; do
  [[ -e $p ]] && items+=("$p")
done
items+=(logs)
tar -czf results_dgx_extra.tar.gz.tmp "${items[@]}" && mv results_dgx_extra.tar.gz.tmp results_dgx_extra.tar.gz
echo "[bundle_extra] results_dgx_extra.tar.gz ($(du -h results_dgx_extra.tar.gz | cut -f1)): ${items[*]}"
