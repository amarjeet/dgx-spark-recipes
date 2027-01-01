#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 amarjeet
#
# Run scripts/bench.py against the running server; results go to OUT_DIR/bench.
#
#   ./bench.sh                    checks, decode, prefill, turns
#   ./bench.sh prefill            one test
#   ./bench.sh needle 200000      a fact in the middle of a 200K prompt
#   ./bench.sh reuse 350000       a 4-turn chat that opens with 350K tokens
#   ./bench.sh images 40 100000    a 40 MiB request: images behind 100K tokens of text
# For clean decode numbers start the server with NO_GLOBAL_SAM=1: otherwise it
# drafts from earlier replies and a repeated prompt looks faster than it is.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"
mkdir -p "${OUT_DIR}/bench"
export BASE="http://$(probe_host):${PORT}" MODEL="${SERVED_MODEL_NAME}" OUT="${OUT_DIR}/bench/$(date +%Y%m%dT%H%M%S).jsonl"
curl -fsS --max-time 5 "${BASE}/health" >/dev/null || { printf 'nothing answering at %s\n' "${BASE}" >&2; exit 1; }
if (( $# )); then python3 "${EXPERIMENT_DIR}/scripts/bench.py" "$@"
else for t in checks decode prefill turns; do python3 "${EXPERIMENT_DIR}/scripts/bench.py" "${t}"; done; fi
printf 'saved %s\n' "${OUT}"
