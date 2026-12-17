#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Stop whichever profile is running, and nothing else. KILL=1 sends SIGKILL at once.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"
ENG_PID="" HTTP_PID="" RUNTIME_DIR="" PROFILE=""
# shellcheck disable=SC1090
if [[ -f "${STATE_FILE}" ]]; then source "${STATE_FILE}"; fi
end_pid() {
  pid_is "$1" "$2" || return 0
  if [[ "${KILL:-0}" != 1 ]]; then
    kill "$1" 2>/dev/null || true
    for _ in {1..40}; do pid_is "$1" "$2" || break; sleep 0.25; done
  fi
  if pid_is "$1" "$2"; then kill -9 "$1" 2>/dev/null || true; fi
  # A dying engine loses its /proc exe link first and returns ~60 GiB after; a
  # restart needs that memory, so wait for the pid itself to go.
  for _ in {1..240}; do [[ -d "/proc/$1" ]] || break; sleep 0.25; done
  printf 'stopped %s (pid %s)\n' "$(basename "$2")" "$1"
}
end_pid "${HTTP_PID}" "${BIN_DIR}/q4_http"
end_pid "${ENG_PID}" "${BIN_DIR}/q4_engine"
for c in "${HTTP_CONTAINER}" "${ENGINE_CONTAINER}"; do
  docker container inspect "${c}" >/dev/null 2>&1 || continue
  mkdir -p "${OUT_DIR}/logs"; docker logs --tail 5000 "${c}" >"${OUT_DIR}/logs/${c}.log" 2>&1 || true
  if [[ "${KILL:-0}" == 1 ]]; then docker kill "${c}" >/dev/null 2>&1 || true; else docker stop -t 10 "${c}" >/dev/null 2>&1 || true; fi
  docker rm -f "${c}" >/dev/null && printf 'stopped %s\n' "${c}"
done
if [[ "${RUNTIME_DIR}" == /dev/shm/aldrise-qwen4.* ]]; then rm -rf -- "${RUNTIME_DIR}"; fi
rm -f "${STATE_FILE}"
