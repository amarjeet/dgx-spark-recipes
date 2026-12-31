#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 amarjeet
#
# Download the checkpoint (59.0 GiB) and two draft models (1.2 GiB) into the
# Hugging Face cache, checking every file against manifests/. Resumable.
#
#   ./download.sh                 download what is missing, verify, stamp
#   ./download.sh --verify-only   re-hash what is on disk, download nothing
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"

case "${1:-}" in
  "") ;;
  --verify-only)
    for m in "${MANIFESTS[@]}"; do FORCE_VERIFY=1 verify_snapshot "${m}"; printf 'verified %s\n' "${m}"; done; exit 0 ;;
  *) sed -n '5,9p' "$0" | sed 's/^# \?//'; exit 2 ;;
esac

resolve_hf_token
[[ -n "${HF_TOKEN}" ]] || printf 'note: no HF token; the repos are public, but anonymous access has a lower rate limit\n' >&2
mkdir -p "${HF_HOME}/hub"
for m in "${MANIFESTS[@]}"; do
  need="$(python3 - "$(manifest "${m}")" "$(repo_dir "${m}")" <<'PY'
import json, os, sys
left = 0
for f in json.load(open(sys.argv[1]))["files"]:
    blob = os.path.join(sys.argv[2], "blobs", f["blob"])
    have = max((os.path.getsize(p) for p in (blob, blob + ".incomplete") if os.path.exists(p)), default=0)
    left += max(0, f["bytes"] - have)
print(left)
PY
)"
  avail="$(df -B1 --output=avail "${HF_HOME}/hub" | tail -1 | tr -d ' ')"
  printf '\n== %s: %s to download, %s free\n' "${m}" "$(gib "${need}")" "$(gib "${avail}")"
  (( avail >= need + DISK_RESERVE_GIB * GIB )) || { printf 'error: not enough disk\n' >&2; exit 1; }
  for (( i = 1; ; i++ )); do
    if python3 -u "${EXPERIMENT_DIR}/scripts/download_snapshot.py" --manifest "$(manifest "${m}")" --hf-home "${HF_HOME}"; then break; fi
    (( i < ${RETRIES:-20} )) || { printf 'FAILED after %d attempts\n' "${i}" >&2; exit 1; }
    printf 'attempt %d failed; retrying in 10s\n' "${i}" >&2; sleep 10
  done
  verify_snapshot "${m}"
done
printf '\nall weights present and verified\n'
