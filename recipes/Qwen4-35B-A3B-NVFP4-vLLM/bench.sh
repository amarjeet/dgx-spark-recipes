#!/usr/bin/env bash
#
# Throughput against the running server, results appended to
# OUT_DIR/bench-<profile>-<timestamp>.jsonl:
#   decode   scripts/bench_tps.py at each concurrency (one warm-up request first)
#   prefill  scripts/bench_prefill.py at each prompt length (time to first token)
#
# Usage: ./bench.sh [CONCURRENCIES] [MAX_TOKENS] [PREFILL_TOKENS]
#        default: 1,4,8 1024 32000,128000      PREFILL_TOKENS=none skips prefill
#        EFFORT=none ./bench.sh 1 512
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"
CONCS="${1:-1,4,8}"
MAX_TOKENS="${2:-1024}"
PREFILL="${3:-32000,128000}"

curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 || {
  printf 'error: nothing answering on :%s. Run ./start.sh first.\n' "${PORT}" >&2; exit 1; }
profile="$(cat "${ACTIVE_PROFILE_FILE}" 2>/dev/null || printf unknown)"
mkdir -p "${OUT_DIR}"
out="${OUT_DIR}/bench-${profile}-$(date +%Y%m%dT%H%M%S).jsonl"
export PORT MODEL="${SERVED_MODEL_NAME}"

printf 'profile %s, concurrency %s, %s tokens each, effort %s\n' "${profile}" "${CONCS}" "${MAX_TOKENS}" "${EFFORT:-low}"
python3 "${EXPERIMENT_DIR}/scripts/bench_tps.py" 1 128 >/dev/null
python3 "${EXPERIMENT_DIR}/scripts/bench_tps.py" "${CONCS}" "${MAX_TOKENS}" | tee "${out}"
if [[ "${PREFILL}" != none ]]; then
  for n in ${PREFILL//,/ }; do python3 "${EXPERIMENT_DIR}/scripts/bench_prefill.py" "${n}" | tee -a "${out}"; done
fi
printf 'MemAvailable %s\nresults: %s\n' "$(human_bytes "$(mem_available_bytes)")" "${out}"
