#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 amarjeet
#
# Stop the server this recipe started. SIGTERM, then SIGKILL after STOP_TIMEOUT.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"
if pid="$(server_pid)"; then
  kill -TERM "${pid}"
  for (( i = 0; i < STOP_TIMEOUT; i++ )); do kill -0 "${pid}" 2>/dev/null || break; sleep 1; done
  if kill -0 "${pid}" 2>/dev/null; then printf 'still alive after %ss; SIGKILL\n' "${STOP_TIMEOUT}"; kill -KILL "${pid}"; fi
  printf 'stopped pid %s\n' "${pid}"
else printf 'not running\n'; fi
rm -f "${PID_FILE}"
