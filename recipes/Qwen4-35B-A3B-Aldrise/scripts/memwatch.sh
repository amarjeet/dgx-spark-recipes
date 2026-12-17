#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# SIGKILL this recipe's server when MemAvailable stays under KILL_FLOOR_GIB for
# three samples a second apart. start.sh launches it with the engine, so it
# covers the load; it exits when the server does.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/profiles.sh"
low=0 lowest=""
while [[ -f "${STATE_FILE}" ]]; do
  avail="$(mem_available_bytes)"
  if [[ -z "${lowest}" ]] || (( avail < lowest - GIB / 2 )); then lowest="${avail}"; printf '[%s] lowest MemAvailable %s\n' "$(date -Is)" "$(gib "${avail}")"; fi
  if (( avail < KILL_FLOOR_GIB * GIB )); then low=$(( low + 1 )); else low=0; fi
  if (( low >= 3 )); then
    printf '[%s] KILLING: MemAvailable %s < %s GiB\n' "$(date -Is)" "$(gib "${avail}")" "${KILL_FLOOR_GIB}"
    KILL=1 "${EXPERIMENT_DIR}/stop.sh"; exit 2
  fi
  sleep 1
  [[ -n "$(running_profile)" ]] || break
done
printf '[%s] server gone\n' "$(date -Is)"
