#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 amarjeet
#
# Measurements against the running server, with upstream's own tools, saved
# as JSON in OUT_DIR:
#   ./bench.sh             smoke checks, then decode at 1/2/4 streams,
#                          prefill at 2K/8K/32K/128K, needle at 128K
#   ./bench.sh smoke       upstream's tools/smoke.py only
#   ./bench.sh -- ARGS     upstream's tools/bench.py with ARGS
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/profiles.sh"
host=$(sed -n 's/^host=//p' "${OUT_DIR}/state" 2>/dev/null || true)
[[ -z "${host}" || "${host}" == 0.0.0.0 ]] && host=127.0.0.1
port=$(sed -n 's/^port=//p' "${OUT_DIR}/state" 2>/dev/null || true)
profile=$(sed -n 's/^profile=//p' "${OUT_DIR}/state" 2>/dev/null || true)
export API_URL="http://${host}:${port:-${PORT}}"
mkdir -p "${OUT_DIR}"
stamp="${profile:-unknown}-$(date +%Y%m%d-%H%M%S)"
cd "${UPSTREAM_DIR}"
smoke() { python3 -I tools/smoke.py --url "${API_URL}" --model "${SERVED_NAME}" --json "${OUT_DIR}/smoke-${stamp}.json"; }
case "${1:-}" in
  smoke) smoke ;;
  --) shift; python3 -I tools/bench.py --url "${API_URL}" --model "${SERVED_NAME}" --out "${OUT_DIR}/bench-${stamp}.json" "$@" ;;
  "") smoke
      python3 -I tools/bench.py --url "${API_URL}" --model "${SERVED_NAME}" --out "${OUT_DIR}/bench-${stamp}.json" \
        --suite prefill,decode,multi,needle --prefill-sizes 2k,8k,32k,128k --streams 1,2,4 --needle-sizes 128k ;;
  *) die "unknown argument: $1 (smoke, or -- followed by tools/bench.py arguments)" ;;
esac
