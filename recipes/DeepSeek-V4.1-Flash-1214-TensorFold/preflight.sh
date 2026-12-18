#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 amarjeet
#
# Assert everything start.sh depends on, before a load that takes minutes and
# leaves ~4 GiB of a 121.7 GiB box free.
#
#   ./preflight.sh [PROFILE]                 everything
#   ./preflight.sh --weights-only [PROFILE]  checkout, image and weights only
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/profiles.sh"

WEIGHTS_ONLY=0
[[ "${1:-}" == --weights-only ]] && { WEIGHTS_ONLY=1; shift; }
select_profile "${1:-}"
upstream_env

fail=0
ok()   { printf '  ok    %s\n' "$*"; }
note() { printf '  warn  %s\n' "$*"; }
bad()  { printf '  FAIL  %s\n' "$*"; fail=1; }
info "preflight: profile ${PROFILE} (context ${CONTEXT}, vision ${VISION}, attic ${ATTIC})"

# --- code ----------------------------------------------------------------------
if upstream_checkout_ok; then ok "upstream checkout ${UPSTREAM_DIR} @ ${UPSTREAM_COMMIT:0:12}"
else bad "upstream checkout missing or modified: ${UPSTREAM_DIR} (./build.sh)"; fi
IMAGE=$(upstream_eval 'echo $IMAGE' 2>/dev/null || true)
if [[ -n "${IMAGE}" ]] && docker image inspect "${IMAGE}" >/dev/null 2>&1; then ok "image ${IMAGE}"
else bad "image ${IMAGE:-?} not built (./build.sh)"; fi

# --- weights -------------------------------------------------------------------
if python3 -I "${EXPERIMENT_DIR}/scripts/link_view.py" "${MANIFEST}" "${MODEL_SNAPSHOT}" "${MODEL_VIEW}" --check >/dev/null; then
  ok "weights ${MODEL_ID} @ ${MODEL_REVISION:0:12}, hard-linked at ${MODEL_VIEW}"
else bad "weights incomplete (./download.sh)"; fi
if [[ -s "${PACKED_ENGRAM_DIR}/engram-l1-r0of1.bin" && -s "${PACKED_ENGRAM_DIR}/engram-l14-r0of1.bin" ]]; then
  ok "Engram tables packed in ${PACKED_ENGRAM_DIR}"
  [[ ! -d "${ENGRAM_VIEW}" ]] || note "raw Engram shards are no longer needed: ./download.sh --prune-engram frees 189 GiB"
elif python3 -I "${EXPERIMENT_DIR}/scripts/link_view.py" "${ENGRAM_MANIFEST}" "${ENGRAM_SNAPSHOT}" "${ENGRAM_VIEW}" --check >/dev/null; then
  ok "Engram shards ${ENGRAM_ID} @ ${ENGRAM_REVISION:0:12} (packed on first start)"
else bad "Engram shards incomplete (./download.sh)"; fi

# Packing writes 189 GiB, and the first load writes a ~108 GiB fast-load copy.
need=0
[[ -s "${PACKED_ENGRAM_DIR}/engram-l14-r0of1.bin" ]] || need=$((need + 203073077576))
prepared=$(upstream_eval 'echo $PREPARED_DIR' 2>/dev/null || true)
[[ -n "$(ls -A "${prepared}" 2>/dev/null)" ]] || need=$((need + 116577850965))
mkdir -p "${DSV41_CACHE_ROOT}"
avail=$(df -B1 --output=avail "${DSV41_CACHE_ROOT}" | tail -1 | tr -d ' ')
if (( avail >= need + DISK_RESERVE_BYTES )); then ok "disk: $((avail >> 30)) GiB free, $((need >> 30)) GiB still to be written"
else bad "disk: $((avail >> 30)) GiB free, $(( (need + DISK_RESERVE_BYTES) >> 30 )) GiB needed"; fi

(( WEIGHTS_ONLY )) && { (( fail == 0 )) || exit 1; exit 0; }

# --- host ----------------------------------------------------------------------
grep -qw 'kho=off' /proc/cmdline && ok "kho=off on the kernel command line" \
  || note "kho=off is not on the kernel command line (upstream requires it for spark-attic)"
wbf=$(cat /proc/sys/vm/watermark_boost_factor 2>/dev/null || echo '?')
[[ "${wbf}" == 0 ]] && ok "vm.watermark_boost_factor=0" \
  || note "vm.watermark_boost_factor=${wbf}: upstream sets 0 against ~550 MiB watermark dips (sudo sysctl -w vm.watermark_boost_factor=0)"
if systemctl is-active --quiet display-manager 2>/dev/null; then
  note "a display manager is running: it costs 1-2 GiB, and spark-attic lends nothing while a display is up"
fi
attic=0; [[ -S /run/spark-attic/attic.sock && -e /etc/spark-attic/key ]] && attic=1
case "${ATTIC}" in
  1) (( attic )) && ok "spark-attic is lending (+2,044 MiB)" \
       || bad "profile ${PROFILE} needs spark-attic (/run/spark-attic/attic.sock); use the text or vision profile without it" ;;
  auto) (( attic )) && ok "spark-attic found: it will be used" || note "no spark-attic: its 2 GiB is not available, hence the 512K context" ;;
esac

# --- tenancy -------------------------------------------------------------------
mine=0
[[ "$(docker inspect -f '{{.State.Running}}' "${CONTAINER_NAME}" 2>/dev/null)" == true ]] && mine=1
others=$(docker ps --format '{{.Names}}' | grep -vxF -e "${CONTAINER_NAME}" -e "${VISION_CONTAINER}" || true)
gpu_others=""
for c in ${others}; do
  [[ "$(docker inspect -f '{{json .HostConfig.DeviceRequests}}' "$c" 2>/dev/null)" == *gpu* ]] && gpu_others+="$c "
done
procs=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | grep -v 'tensorfold-dsv41' || true)
if [[ -z "${gpu_others}" && -z "${procs}" ]]; then ok "no other GPU tenant"
else bad "other GPU tenants: ${gpu_others}${procs:+$(tr '\n' ' ' <<<"${procs}")} -- this model needs the whole box"; fi

if (( mine )); then
  ok "${CONTAINER_NAME} is running (start.sh restart replaces it)"
else
  if ss -ltn "sport = :${PORT}" 2>/dev/null | grep -q LISTEN; then bad "port ${PORT} is in use"; else ok "port ${PORT} is free"; fi
  mem=$(mem_available_gib)
  if awk -v a="${mem}" -v m="${MIN_AVAIL_GIB}" 'BEGIN {exit !(a >= m)}'; then ok "MemAvailable ${mem} GiB (needs ${MIN_AVAIL_GIB})"
  else bad "MemAvailable ${mem} GiB, ${MIN_AVAIL_GIB} needed: stop other servers, browsers and IDEs first"; fi
fi

(( fail == 0 )) || { info "preflight failed"; exit 1; }
info "preflight passed"
