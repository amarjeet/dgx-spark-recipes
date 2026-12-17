#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Run scripts/bench.py against the running server; results in OUT_DIR.
#
# Usage: ./bench.sh [TEST...]     default: checks decode prefill turns "needle 200000"
#        BASE=http://127.0.0.1:8016 LABEL=vllm ./bench.sh     # the vLLM recipe, same tests
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"
export BASE="${BASE:-http://$(probe_host):${PORT}}" MODEL="${SERVED_MODEL_NAME}"
curl --noproxy '*' -fsS "${BASE}/health" >/dev/null || { printf 'error: nothing answering at %s\n' "${BASE}" >&2; exit 1; }
LABEL="${LABEL:-$(running_profile)}"
mkdir -p "${OUT_DIR}"
export OUT="${OUT_DIR}/bench-${LABEL:-unknown}-$(date +%Y%m%dT%H%M%S).jsonl"
(( $# )) || set -- checks decode prefill turns 'needle 200000'
for t in "$@"; do
  # shellcheck disable=SC2086
  python3 "${EXPERIMENT_DIR}/scripts/bench.py" ${t}
done
printf 'MemAvailable %s\nresults: %s\n' "$(gib "$(mem_available_bytes)")" "${OUT}"
