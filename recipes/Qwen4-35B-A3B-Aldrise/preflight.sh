#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Assert everything start.sh depends on, before a load is attempted.
#
# Usage: ./preflight.sh [native|vision]
#        STATIC_ONLY=1 ./preflight.sh      # skip port, GPU and memory (restart uses it)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"
select_profile "${1:-${DEFAULT_PROFILE}}"
fail=0
ok()  { printf '  OK    %s\n' "$*"; }
bad() { printf '  FAIL  %s\n' "$*"; fail=1; }
printf 'preflight: %s (experts %s, kv %s, window %s, %s streams)\n' "${PROFILE}" "${MOE_VARIANT}" "${KV_DTYPE}" "${MAX_CTX}" "${MAX_BATCH}"

[[ "$(uname -m)" == aarch64 ]] && ok aarch64 || bad 'not aarch64'
if [[ -x "${BIN_DIR}/q4_engine" && -x "${BIN_DIR}/q4_http" && -f "${BIN_DIR}/libdual_sam_v2.so" ]]; then
  ok "engine built in ${BIN_DIR}"
else bad 'engine not built (run: ./build.sh)'; fi
[[ "$(git -C "${FORK_DIR}" rev-parse HEAD 2>/dev/null)" == "${FORK_COMMIT}" ]] \
  && ok "source at ${FORK_COMMIT:0:12}" || bad "source is not at ${FORK_COMMIT:0:12} (run: ./build.sh)"

if [[ ! -d "$(model_dir)" ]]; then bad 'pinned checkpoint not in the HF cache (run: ./download.sh)'
elif ! verify_sidecars; then bad 'sidecars missing or corrupt (run: ./download.sh)'
elif out="$(python3 -B "${FORK_DIR}/scripts/check_v8_assets.py" "${HOT32K}" "${W13}" "${W2}" "${QUANT_CAL}" "${HF_HOME}/hub" "$(model_dir)" 0 2>&1)"; then
  ok "sidecars sha256 verified; ${out}"
else bad "${out}"; fi

if [[ "${PROFILE}" == vision ]]; then
  docker image inspect "${IMAGE}" >/dev/null 2>&1 && ok 'runtime image present' || bad "image not pulled (run: docker pull ${IMAGE})"
fi

if [[ "${STATIC_ONLY:-0}" != 1 ]]; then
  up="$(running_profile)"
  [[ -z "${up}" ]] && ok 'neither profile is running' || bad "${up} is running (./start.sh restart ${PROFILE} replaces it)"
  [[ -z "$(ss -Hltn "sport = :${PORT}")" ]] && ok "port ${PORT} free" || bad "port ${PORT} is in use"
  apps="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)"
  [[ -z "${apps}" ]] && ok 'GPU has no other compute process' || bad "GPU in use: ${apps//$'\n'/; }"
  avail="$(mem_available_bytes)"
  (( avail >= NEED_GIB * GIB )) && ok "MemAvailable $(gib "${avail}") >= ${NEED_GIB} GiB" \
    || bad "MemAvailable $(gib "${avail}") < ${NEED_GIB} GiB; stop the other model server"
fi
(( fail == 0 )) || { printf 'preflight FAILED\n' >&2; exit 1; }
printf 'preflight passed\n'
