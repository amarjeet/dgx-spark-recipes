#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 amarjeet
#
# Assert everything start.sh depends on, before a load:
#
#   1. Platform. aarch64 GB10; the venv's torch sees the GPU and has the FP4
#      GEMM (without it NVFP4 runs emulated, about 17x slower).
#   2. Weights. The pinned snapshot is complete and matches the manifest.
#   3. Memory. The GPU cap plus the host side must fit MemAvailable and still
#      leave HOST_FLOOR_GIB for the server this one shares the pool with.
#   4. Tenancy and port. Co-tenants are listed, not refused; the port must be
#      free.
#
# Usage: ./preflight.sh
set -euo pipefail

case "${1:-}" in
  -h|--help) sed -n '5,17p' "$0" | sed 's/^# \?//'; exit 0 ;;
esac

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"

fail=0
ok()   { printf '  ok    %s\n' "$*"; }
bad()  { printf '  FAIL  %s\n' "$*"; fail=1; }

printf 'Karpo Decision 31B NVFP4 preflight (max_length %s, port %s)\n' "${MAX_LENGTH}" "${PORT}"

printf '\nplatform\n'
if require_aarch64 2>/dev/null; then ok "aarch64"; else bad "not aarch64"; fi
if [[ ! -x "${PYTHON}" ]]; then
  bad "no venv at ${VENV}; run ./setup.sh"
elif versions="$("${PYTHON}" -c '
import torch, transformers
from karpo_decision.serve import nvfp4
assert torch.cuda.get_device_capability() == (12, 1), "GPU is not compute capability 12.1"
assert nvfp4.native(torch.device("cuda")), "no FP4 GEMM"
print("torch", torch.__version__ + ", transformers", transformers.__version__ + ", native FP4 GEMM, sm_121")' 2>&1)"; then
  ok "venv ${VENV}: ${versions}"
else
  bad "venv ${VENV}: $(tail -n 1 <<<"${versions}"); run ./setup.sh"
fi

printf '\nweights\n'
if out="$(verify_snapshot 2>&1)"; then
  ok "${MODEL_ID} @ ${MODEL_REVISION:0:12}: ${out}"
else
  bad "snapshot: ${out}"
  printf '        run: ./download.sh\n'
fi

printf '\nmemory\n'
avail="$(mem_available_bytes)"
need="$(admission_bytes)"
budget_table
printf '    MemAvailable now     %s, need %s\n' "$(human_bytes "${avail}")" "$(human_bytes "${need}")"
if server_running; then
  ok "already running (pid $(server_pid)); its memory is already counted in MemAvailable"
elif (( avail >= need )); then
  ok "fits: at least $(human_bytes "$(( avail - $(budget_bytes) ))") would remain"
else
  bad "needs $(human_bytes "${need}") available, have $(human_bytes "${avail}")"
  printf '        free memory first, or lower both limits: MAX_LENGTH=16384 GPU_CAP_GIB=26 ./start.sh\n'
fi

printf '\ntenancy\n'
others="$(docker ps --format '{{.Names}}  {{.Image}}' 2>/dev/null || true)"
if [[ -n "${others}" ]]; then
  printf '  sharing the pool with:\n%s\n' "$(printf '%s\n' "${others}" | sed 's/^/    /')"
else
  ok "no containers running"
fi
if awk -v m="${MEMWATCH_MIN_GIB}" 'BEGIN {exit !(m > 5)}'; then
  ok "this watchdog (${MEMWATCH_MIN_GIB} GiB) fires before ALDRISE's (5 GiB)"
else
  bad "MEMWATCH_MIN_GIB=${MEMWATCH_MIN_GIB} is not above ALDRISE's 5 GiB; it could be stopped first"
fi

printf '\nport\n'
if ss -ltn "sport = :${PORT}" 2>/dev/null | tail -n +2 | grep -q .; then
  if server_running; then ok "port ${PORT} held by this server (pid $(server_pid))"
  else bad "port ${PORT} is already in use by something else"; fi
else
  ok "port ${PORT} is free"
fi

printf '\n'
if (( fail )); then printf 'preflight FAILED\n'; exit 1; fi
printf 'preflight passed\n'
