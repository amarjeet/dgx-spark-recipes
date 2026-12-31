#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 amarjeet
#
# Is it up, what does it hold, and how much memory is left.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"
if pid="$(server_pid)"; then
  printf 'process  : pid %s, up %s\n' "${pid}" "$(ps -o etime= -p "${pid}" | tr -d ' ')"
  printf 'gpu      : %s MiB\n' "$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' -v p="${pid}" '$1 == p {print $2}')"
else printf 'process  : not running\n'; fi
printf 'health   : %s\n' "$(curl -fsS --max-time 5 "http://$(probe_host):${PORT}/health" 2>/dev/null || printf 'no answer on port %s' "${PORT}")"
printf 'memory   : %s available\n' "$(gib "$(mem_available_bytes)")"
if [[ -f "${MEMWATCH_LOG}" ]]; then tail -n 2 "${MEMWATCH_LOG}"; fi
