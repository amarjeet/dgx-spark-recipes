#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Which profile is up, is it answering, is the host healthy.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"
up="$(running_profile)"
printf 'profile  : %s\n' "${up:-not running}"
if curl --noproxy '*' -fsS --max-time 3 "http://$(probe_host):${PORT}/health" 2>/dev/null; then printf '\n'; else printf 'endpoint : nothing on :%s\n' "${PORT}"; fi
printf 'memory   : MemAvailable %s\n' "$(gib "$(mem_available_bytes)")"
tail -n 2 "${OUT_DIR}/logs/memwatch.log" 2>/dev/null || true
