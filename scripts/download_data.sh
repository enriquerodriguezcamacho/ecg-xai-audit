#!/usr/bin/env bash
# Download PTB-XL 1.0.3 (CSVs + records100) and PTB-XL+ 1.0.1 (features + ECGDeli fiducials) into data/raw/
# and verify every file against the dataset's SHA256SUMS.txt (SPEC §2.1). Resumable: rerun fetches only missing files
# and re-fetches files whose checksum fails. Raw files are made read-only on success.
# Source: the physionet-open S3 mirror (physionet.org answers 302 to it; without --location curl saves empty bodies).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PARALLEL="${PARALLEL:-32}"

# name | base url | local dir | pinned sha256 of SHA256SUMS.txt | grep -E filter of needed paths
DATASETS=(
  "ptbxl|https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3|data/raw/ptbxl/1.0.3|b7224b92b341511ec3ceb13dc6652079b2c36a06504bcb49506f157f51dc695d|^(ptbxl_database[.]csv|scp_statements[.]csv|RECORDS|LICENSE[.]txt|records100/.*)$"
  "ptbxl_plus|https://physionet-open.s3.amazonaws.com/ptb-xl-plus/1.0.1|data/raw/ptbxl_plus/1.0.1|1bed47b5cc4584f0b2fd9da66187efd473f43f0410392669aa3435bb8fd5bd10|^(LICENSE[.]txt|RECORDS|features/[^/]+[.]csv|fiducial_points/ecgdeli/.*)$"
)

fetch_list() {  # $1 base url, $2 dir, $3 file with relative paths to fetch
  local base="$1" dir="$2" list="$3" cfg
  [[ -s "$list" ]] || return 0
  cfg="$(mktemp)"
  while IFS= read -r rel; do
    [[ -e "$dir/$rel" ]] && chmod u+w "$dir/$rel"
    printf 'url = "%s/%s"\noutput = "%s/%s"\n' "$base" "$rel" "$dir" "$rel" >>"$cfg"
  done <"$list"
  echo "  fetching $(wc -l <"$list") files (parallel $PARALLEL)"
  curl --location --parallel --parallel-max "$PARALLEL" --retry 5 --retry-delay 2 --fail --silent --show-error \
    --create-dirs -K "$cfg" || echo "  curl reported errors; checksum step will decide"
  rm -f "$cfg"
}

verify() {  # $1 dir; prints relative paths that fail or are missing into $2
  local dir="$1" out="$2"
  (cd "$dir" && sha256sum -c --quiet SHA256SUMS.subset.txt 2>/dev/null || true) \
    | sed -n 's/: FAILED.*$//p' >"$out"
}

status=0
for entry in "${DATASETS[@]}"; do
  IFS='|' read -r name base rel_dir pin filter <<<"$entry"
  dir="$ROOT/$rel_dir"
  echo "== $name -> $rel_dir"
  mkdir -p "$dir"
  if [[ ! -s "$dir/SHA256SUMS.txt" ]]; then
    curl --location --fail --silent --show-error --retry 5 -o "$dir/SHA256SUMS.txt" "$base/SHA256SUMS.txt"
  fi
  got="$(sha256sum "$dir/SHA256SUMS.txt" | cut -d' ' -f1)"
  if [[ "$got" != "$pin" ]]; then
    echo "  SHA256SUMS.txt hash $got != pinned $pin" >&2; exit 1
  fi
  awk -v re="$filter" '{ p = substr($0, index($0, $2)); if (p ~ re) print }' "$dir/SHA256SUMS.txt" \
    >"$dir/SHA256SUMS.subset.txt.tmp"
  [[ -e "$dir/SHA256SUMS.subset.txt" ]] && chmod u+w "$dir/SHA256SUMS.subset.txt"
  mv "$dir/SHA256SUMS.subset.txt.tmp" "$dir/SHA256SUMS.subset.txt"
  n_subset="$(wc -l <"$dir/SHA256SUMS.subset.txt")"
  echo "  subset: $n_subset files"

  missing="$(mktemp)"
  awk '{ print substr($0, index($0, $2)) }' "$dir/SHA256SUMS.subset.txt" | while IFS= read -r rel; do
    [[ -e "$dir/$rel" ]] || echo "$rel"
  done >"$missing"
  fetch_list "$base" "$dir" "$missing"

  failed="$(mktemp)"
  verify "$dir" "$failed"
  if [[ -s "$failed" ]]; then
    echo "  $(wc -l <"$failed") files failed or missing; re-fetching once"
    fetch_list "$base" "$dir" "$failed"
    verify "$dir" "$failed"
  fi
  if [[ -s "$failed" ]]; then
    echo "  SHA256 FAILED for $(wc -l <"$failed") files:" >&2; head -20 "$failed" >&2; status=1
  else
    find "$dir" -type f -exec chmod a-w {} +
    echo "  SHA256 OK: $n_subset files"
  fi
  rm -f "$missing" "$failed"
done
exit "$status"
