#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 amarjeet
#
# memwatch.sh <pid>: SIGKILL the server when MemAvailable stays under
# KILL_FLOOR_GIB for three samples a second apart. An exhausted pool hangs a
# GB10 instead of raising an OOM. start.sh runs it from the start of the load.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/profiles.sh"
pid="${1:?usage: memwatch.sh <pid>}" low=0 lowest=""
while kill -0 "${pid}" 2>/dev/null; do
  avail="$(mem_available_bytes)"
  if [[ -z "${lowest}" ]] || (( avail < lowest - GIB / 2 )); then
    lowest="${avail}"; printf '[%s] lowest MemAvailable %s\n' "$(date -Is)" "$(gib "${avail}")"
  fi
  if (( avail < KILL_FLOOR_GIB * GIB )); then low=$(( low + 1 )); else low=0; fi
  if (( low >= 3 )); then
    printf '[%s] KILLING pid %s: %s < %s GiB\n' "$(date -Is)" "${pid}" "$(gib "${avail}")" "${KILL_FLOOR_GIB}"
    kill -KILL "${pid}" 2>/dev/null || true; exit 2
  fi
  sleep 1
done
printf '[%s] server gone\n' "$(date -Is)"
