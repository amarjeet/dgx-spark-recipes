#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 amarjeet
#
# One screen of "is it up, what does it hold, and is the shared pool healthy".
#
# Usage: ./status.sh
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"

printf 'recipe   : %s\n' "${EXPERIMENT_NAME}"
printf 'model    : %s @ %s\n' "${MODEL_ID}" "${MODEL_REVISION:0:12}"

if pid="$(server_pid)"; then
  printf 'process  : pid %s, up %s\n' "${pid}" "$(ps -o etime= -p "${pid}" | tr -d ' ')"
  printf 'gpu      : %s MiB (nvidia-smi)\n' \
    "$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' -v p="${pid}" '$1 == p {print $2}')"
  if pgrep -f "${EXPERIMENT_DIR}/scripts/memwatch.sh ${pid}" >/dev/null; then
    printf 'watchdog : running, fires under %s GiB (ALDRISE'"'"'s: 5)\n' "${MEMWATCH_MIN_GIB}"
  else
    printf 'watchdog : NOT running -- restart with ./stop.sh && ./start.sh\n'
  fi
else
  printf 'process  : not running\n'
fi
printf 'health   : %s\n' "$(curl -fsS --max-time 5 "http://$(probe_host):${PORT}/healthz" 2>/dev/null || printf 'no answer on port %s' "${PORT}")"
printf 'host     : MemAvailable %s of %s, MemFree %s\n' \
  "$(human_bytes "$(mem_available_bytes)")" "$(human_bytes "$(mem_total_bytes)")" "$(human_bytes "$(mem_free_bytes)")"
others="$(docker ps --format '{{.Names}}' 2>/dev/null | paste -sd, - || true)"
printf 'sharing  : %s\n' "${others:-no containers}"
if [[ -f "${MEMWATCH_LOG}" ]]; then tail -n 3 "${MEMWATCH_LOG}" | sed 's/^/  /'; fi
