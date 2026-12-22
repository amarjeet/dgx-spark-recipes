#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 amarjeet
#
# Start DeepSeek-V4.1-Flash-1214 through upstream's start.sh: it prepares what
# is missing (Engram packing, RoPE tables and AOT kernels for this context),
# waits for memory, starts its memory guard, launches the container, waits
# until the API answers and sends one chat request.
#
#   ./start.sh [restart] [PROFILE]     PROFILE: text (default), vision, full
#
#   profile  context  vision  needs
#   text     512K     off     nothing else on the box
#   vision   512K     native  nothing else on the box
#   full     1M       native  spark-attic (upstream's measured setup)
#
# Any of upstream's knobs can be set in the environment (DRAFTS=0,
# PARALLEL=2, CONTEXT=..., API_KEY=1, ...; see its scripts/config.sh).
#   HOST=0.0.0.0 ./start.sh   listen on every interface (no API key by default)
#   DERISKED=0 ./start.sh     DeepSeek's own weights instead of the DERISKED ones
#   DRY_RUN=1 ./start.sh      print the docker command, start nothing
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/profiles.sh"

ARGS=()
[[ "${1:-}" == restart ]] && { ARGS+=(restart); shift; }
[[ "${1:-}" =~ ^(-h|--help)$ ]] && { sed -n '2,/^set -e/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0; }
select_profile "${1:-}"
upstream_env

if [[ "${DRY_RUN:-0}" != 1 ]]; then
  "${EXPERIMENT_DIR}/preflight.sh" "${PROFILE}"
  mkdir -p "${OUT_DIR}"
  printf 'profile=%s\nderisked=%s\nmodel=%s@%s\ncontext=%s\nvision=%s\nhost=%s\nport=%s\nstarted=%s\n' \
    "${PROFILE}" "${DERISKED}" "${MODEL_ID}" "${MODEL_REVISION:0:12}" "${CONTEXT}" "${VISION}" "${HOST}" "${PORT}" "$(date -Is)" >"${OUT_DIR}/state"
fi
cd "${UPSTREAM_DIR}"
exec ./start.sh "${ARGS[@]}"
