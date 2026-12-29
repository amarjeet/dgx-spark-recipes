#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 amarjeet
#
# Serve Karpo Decision 31B (NVFP4) natively behind a System One API on :8019,
# beside whatever else is using the pool.
#
# Guards, because a native process gets none for free:
#   * preflight.sh's admission: GPU cap + host side + HOST_FLOOR_GIB must fit
#   * server/serve.py's hard cap on torch's allocator (GPU_CAP_GIB)
#   * a systemd user scope with MemoryMax=CGROUP_MEM_GIB (host-side memory)
#   * scripts/memwatch.sh, set to fire before ALDRISE's watchdog does
#
# Usage:
#   ./start.sh
#   HOST=0.0.0.0 ./start.sh                          # LAN; there is no API key
#   MAX_LENGTH=8192 GPU_CAP_GIB=23 ./start.sh        # smaller footprint
set -euo pipefail

case "${1:-}" in
  -h|--help) sed -n '5,18p' "$0" | sed 's/^# \?//'; exit 0 ;;
esac

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"
require_aarch64
for tool in curl systemd-run gcc; do   # gcc: Triton builds its kernel launchers at run time
  command -v "${tool}" >/dev/null || { printf '%s is not on PATH\n' "${tool}" >&2; exit 1; }
done

if server_running; then
  printf 'already running (pid %s) on port %s; stop it first: ./stop.sh\n' "$(server_pid)" "${PORT}"
  exit 0
fi
rm -f "${PID_FILE}"

"${EXPERIMENT_DIR}/preflight.sh" || { printf '\npreflight failed; nothing was started\n' >&2; exit 1; }

mkdir -p "${OUT_DIR}/logs" "${TORCHINDUCTOR_CACHE_DIR}"
archive_ts="$(date '+%Y%m%dT%H%M%S')"
for f in "${LOG_FILE}" "${MEMWATCH_LOG}"; do
  if [[ -s "${f}" ]]; then mv "${f}" "${f%.log}-${archive_ts}.log"; fi
done

READY_URL="http://$(probe_host):${PORT}/healthz"
avail_before="$(mem_available_bytes)"
flags=()
[[ "${TRITON_ATTENTION}" == 1 ]] && flags+=(--triton-attention)

printf '\nlistening : %s:%s\nlog       : %s\n' "${HOST}" "${PORT}" "${LOG_FILE}"
log_event "launch max_length=${MAX_LENGTH} gpu_cap=${GPU_CAP_GIB}GiB triton_attention=${TRITON_ATTENTION} revision=${MODEL_REVISION}" >"${LOG_FILE}"

# systemd-run --scope execs the command in place, so $! is the server's own pid
# and the scope lives exactly as long as it does. setsid detaches it from this
# shell. expandable_segments keeps reserved memory close to what is used.
setsid nohup systemd-run --user --scope --quiet --collect \
    --unit "${SCOPE_UNIT}" \
    -p "MemoryMax=${CGROUP_MEM_GIB}G" -p MemorySwapMax=0 \
    env HF_HOME="${HF_HOME}" HF_HUB_OFFLINE=1 \
        TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR}" \
        GPU_CAP_GIB="${GPU_CAP_GIB}" \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        PYTHONUNBUFFERED=1 \
        "${PYTHON}" "${EXPERIMENT_DIR}/server/serve.py" \
          --checkpoint "${SNAPSHOT_DIR}" --name "${SERVED_MODEL_NAME}" \
          --host "${HOST}" --port "${PORT}" --max-length "${MAX_LENGTH}" "${flags[@]}" \
    </dev/null >>"${LOG_FILE}" 2>&1 &
pid=$!
printf '%s' "${pid}" >"${PID_FILE}"

# The watchdog starts with the server: the load and warm-up are where the peak is.
export MEMWATCH_MIN_GIB MEMWATCH_MIN_FREE_GIB MEMWATCH_FREE_GATE_GIB MEMWATCH_SAMPLES MEMWATCH_INTERVAL
setsid nohup bash "${EXPERIMENT_DIR}/scripts/memwatch.sh" "${pid}" </dev/null >"${MEMWATCH_LOG}" 2>&1 &
printf 'server    : pid %s; watchdog stops it under %s GiB MemAvailable\n' "${pid}" "${MEMWATCH_MIN_GIB}"

printf 'waiting for %s (load, then a full-length warm-up)\n' "${READY_URL}"
started=${SECONDS}
while ! curl -fsS --max-time 5 "${READY_URL}" >/dev/null 2>&1; do
  if ! kill -0 "${pid}" 2>/dev/null; then
    printf '\nserver exited before becoming ready\n' >&2
    tail -n 40 "${LOG_FILE}" >&2 || true
    grep STOPPING "${MEMWATCH_LOG}" >&2 || true
    rm -f "${PID_FILE}"
    exit 1
  fi
  sleep 2
done

avail_after="$(mem_available_bytes)"
printf '\nready in %ss\n' "$(( SECONDS - started ))"
printf '  measured cost  %s of MemAvailable (budget %s)\n' \
  "$(human_bytes "$(( avail_before - avail_after ))")" "$(human_bytes "$(budget_bytes)")"
printf '  host left      %s MemAvailable\n' "$(human_bytes "${avail_after}")"
grep -E '"event": "(weights|warmup|loaded)"' "${LOG_FILE}" | sed 's/^/  /'
printf '\nendpoint   : POST http://%s:%s/v1/systemone  (model %s)\n' "$(probe_host)" "${PORT}" "${SERVED_MODEL_NAME}"
printf 'next       : ./scripts/smoke.py   ./status.sh   ./stop.sh\n'
