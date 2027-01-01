#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 amarjeet
#
# Serve NemoChonk Nano 95B on :8020 through spark.cu's own launcher.
#
#   ./start.sh            karpo profile: low memory, room for Karpo at 16K
#   ./start.sh solo       upstream's capacity settings; nothing fits beside it
#   DRY_RUN=1 ./start.sh  print the settings and stop
#   HOST=0.0.0.0 ./start.sh     LAN; there is no API key
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"
case "${1:-}" in -h|--help) sed -n '5,10p' "$0" | sed 's/^# \?//'; exit 0 ;; esac
PROFILE="${1:-${PROFILE}}"; load_profile

# launch.sh reads these; an exported value beats every .env file in the checkout.
settings=(
  "SPARK_BIN=${ENGINE_BIN}" "MODEL_DIR=$(snapshot_dir model)" "DFLASH_DIR=$(snapshot_dir dflash)"
  "EAGLE3_FILE=$(snapshot_dir eagle3)/eagle3_v10_crown.safetensors"
  "SPARK_PROFILE=${PRESET}" "SPARK_HOST=${HOST}" "SPARK_PORT=${PORT}" "SPARK_SERVED_NAME=${SERVED_MODEL_NAME}"
  "SPARK_MAX_SEQ=${MAX_SEQ}" "SPARK_KV_TOKENS=${KV_TOKENS}" "SPARK_MAX_BATCH=${MAX_BATCH}" "SPARK_BATCH_MTP=${MAX_BATCH}"
  "SPARK_BITPLANE_INPLACE=${BITPLANE_INPLACE}" "SPARK_NO_VISION=${NO_VISION}"
  "SPARK_NO_THINK_GUARD=${NO_THINK_GUARD}" "SPARK_NO_GLOBAL_SAM=${NO_GLOBAL_SAM}"
  "SPARK_PREFIX_SNAP_POOL_PCT=${SNAPSHOT_POOL_PCT}" "SPARK_MAX_BODY_MIB=${MAX_BODY_MIB}"
  "SPARK_EXTRA_FLAGS=${EXTRA_FLAGS:-}" "SPARK_REQUEST_LOG=1"
  "LD_LIBRARY_PATH=${CUDA_PATH}/lib64"
)
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%s\n' "${settings[@]}" "${FORK_DIR}/scripts/launch.sh"; exit 0; fi

"${EXPERIMENT_DIR}/preflight.sh" "${PROFILE}" || { printf '\nnothing was started\n' >&2; exit 1; }
mkdir -p "${OUT_DIR}/logs"
ts="$(date +%Y%m%dT%H%M%S)"
for f in "${LOG_FILE}" "${MEMWATCH_LOG}"; do if [[ -s "${f}" ]]; then mv "${f}" "${f%.log}-${ts}.log"; fi; done
before="$(mem_available_bytes)"

# --scope and launch.sh both exec in place, so $! stays the server's own pid.
setsid nohup systemd-run --user --scope --quiet --collect --unit "spark-cu-${PORT}" \
  -p "MemoryMax=${CGROUP_MEM_GIB}G" -p MemorySwapMax=0 \
  env "${settings[@]}" "${FORK_DIR}/scripts/launch.sh" </dev/null >"${LOG_FILE}" 2>&1 &
pid=$!
printf '%s' "${pid}" >"${PID_FILE}"
setsid nohup "${EXPERIMENT_DIR}/scripts/memwatch.sh" "${pid}" </dev/null >"${MEMWATCH_LOG}" 2>&1 &
printf 'pid %s, log %s\nwaiting for /health\n' "${pid}" "${LOG_FILE}"

url="http://$(probe_host):${PORT}/health"; t0=${SECONDS}
until curl -fsS --max-time 5 "${url}" 2>/dev/null | grep -q '"ready": *true'; do
  if ! kill -0 "${pid}" 2>/dev/null; then
    printf '\nserver exited before it was ready\n' >&2
    tail -n 40 "${LOG_FILE}" >&2; grep KILLING "${MEMWATCH_LOG}" >&2 || true
    rm -f "${PID_FILE}"; exit 1
  fi
  (( SECONDS - t0 < READY_TIMEOUT )) || { printf 'not ready after %ss; still running, see the log\n' "${READY_TIMEOUT}" >&2; exit 1; }
  sleep 2
done
after="$(mem_available_bytes)"
printf 'ready in %ss: took %s, %s available\n' "$(( SECONDS - t0 ))" "$(gib $(( before - after )))" "$(gib "${after}")"
printf 'conversations up to %s tokens are reused between turns; longer ones are re-read every turn\n' "$(reuse_limit)"
if [[ "${PROFILE}" == karpo ]]; then
  if (( after >= KARPO_NEED_GIB * GIB )); then printf 'Karpo at 16K fits: cd ../Karpo-Decision-31B-NVFP4-torch && MAX_LENGTH=16384 GPU_CAP_GIB=26 ./start.sh\n'
  else printf 'Karpo at 16K wants %s GiB and its preflight will refuse; see README, "Beside Karpo"\n' "${KARPO_NEED_GIB}"; fi
fi
printf 'http://%s:%s/v1  model %s\n' "$(probe_host)" "${PORT}" "${SERVED_MODEL_NAME}"
