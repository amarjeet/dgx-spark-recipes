#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 amarjeet
#
# Assert everything start.sh depends on: engine build and pin, weights,
# memory for the profile, and the port.
#
# Usage: ./preflight.sh [karpo|solo]
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"
PROFILE="${1:-${PROFILE}}"; load_profile
fail=0
ok()  { printf '  ok    %s\n' "$*"; }
bad() { printf '  FAIL  %s\n' "$*"; fail=1; }

printf 'NemoChonk Nano on spark.cu %s: profile %s, preset %s\n' "${FORK_TAG}" "${PROFILE}" "${PRESET}"
if [[ "$(uname -m)" == aarch64 ]]; then ok aarch64; else bad 'not aarch64'; fi
if [[ ! -x "${ENGINE_BIN}" ]]; then bad "no engine at ${ENGINE_BIN}; run ./build.sh"
elif [[ "$(git -C "${FORK_DIR}" rev-parse HEAD 2>/dev/null)" != "${FORK_COMMIT}" ]]; then bad "${FORK_DIR} is not at ${FORK_COMMIT:0:12}; run ./build.sh"
elif missing="$(ldd "${ENGINE_BIN}" | grep 'not found')"; then bad "engine is missing libraries: ${missing}"
else ok "engine ${FORK_COMMIT:0:12}"; fi
for p in "${EXPERIMENT_DIR}"/patches/*.patch; do
  if ! patch_applied "${p}"; then bad "not applied: ${p##*/}; run ./build.sh"
  elif [[ -n "$(git -C "${FORK_DIR}" apply --numstat "${p}" | cut -f3 | while read -r f; do find "${FORK_DIR}/${f}" -newer "${ENGINE_BIN}"; done)" ]]; then
    bad "engine is older than its source; run ./build.sh"
  else ok "patch ${p##*/}"; fi
done

for m in "${MANIFESTS[@]}"; do
  if out="$(verify_snapshot "${m}" 2>&1)"; then ok "weights: ${m}"; else bad "weights: ${out}"; fi
done

if [[ "${SNAPSHOT_POOL_PCT}" =~ ^[0-9]+$ ]] && (( SNAPSHOT_POOL_PCT >= 1 && SNAPSHOT_POOL_PCT <= 100 )); then
  ok "reuse between turns: up to $(reuse_limit) tokens"
else bad "SNAPSHOT_POOL_PCT must be 1 to 100, not ${SNAPSHOT_POOL_PCT}"; fi

if [[ "${MAX_BODY_MIB}" =~ ^[1-9][0-9]*$ ]] && (( MAX_BODY_MIB <= 4096 )); then ok "request bodies: up to ${MAX_BODY_MIB} MiB"
else bad "MAX_BODY_MIB must be 1 to 4096, not ${MAX_BODY_MIB}"; fi

if pid="$(server_pid)"; then bad "already running (pid ${pid}); ./stop.sh first"; fi
avail="$(mem_available_bytes)"
if (( avail >= NEED_GIB * GIB )); then ok "memory: $(gib "${avail}") available, ${NEED_GIB} GiB wanted"
else
  bad "memory: $(gib "${avail}") available, ${NEED_GIB} GiB wanted. Using the GPU now:"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | sed 's/^/          /'
fi
if ss -ltnH "sport = :${PORT}" | grep -q .; then bad "port ${PORT} is in use"; else ok "port ${PORT} is free"; fi
if (( fail )); then printf 'preflight FAILED\n'; exit 1; fi
printf 'preflight passed\n'
