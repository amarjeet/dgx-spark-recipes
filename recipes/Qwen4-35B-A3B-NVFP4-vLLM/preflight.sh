#!/usr/bin/env bash
#
# Assert everything start.sh depends on, before a load is attempted.
#
# Memory is the check that matters. On a unified-memory GB10 vLLM's budget
# (gmu x MemTotal) comes out of the same 121.7 GiB the OS lives on, and an
# exhausted pool hangs the kernel rather than raising an OOM: 0.75 froze a
# Spark outright. So gmu is capped at GMU_CAP, and gmu x MemTotal plus
# MEM_HEADROOM_BYTES must be free. It does not fit beside another large model
# server; the other containers are listed when the check fails.
#
# Usage: ./preflight.sh [standard|max]
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"
select_profile "${1:-${DEFAULT_PROFILE}}"

fail=0
ok()   { printf '  OK    %s\n' "$*"; }
warn() { printf '  WARN  %s\n' "$*"; }
bad()  { printf '  FAIL  %s\n' "$*"; fail=1; }

printf 'preflight: %s (window %s, %s seqs, gmu %s, kv %s, mtp %s, n-gram table %s)\n\n' "${PROFILE}" \
  "${MAX_MODEL_LEN}" "${MAX_NUM_SEQS}" "${GPU_MEMORY_UTILIZATION}" "${KV_CACHE_DTYPE}" "${MTP_TOKENS}" \
  "$([[ "${ENGRAM_DISK_OFFLOAD}" == 1 ]] && printf 'on disk' || printf 'in memory')"

printf 'platform\n'
if require_aarch64 2>/dev/null; then ok "aarch64"; else bad "not aarch64 (found $(uname -m))"; fi
for tool in docker curl python3 nvidia-smi ss; do
  if command -v "${tool}" >/dev/null 2>&1; then ok "${tool} on PATH"; else bad "${tool} is not on PATH"; fi
done
if nvidia-smi >/dev/null 2>&1; then
  ok "GPU: $(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | head -1)"
else
  bad "nvidia-smi failed"
fi
gmu_ok && ok "GPU_MEMORY_UTILIZATION ${GPU_MEMORY_UTILIZATION} <= ${GMU_CAP}" \
       || bad "GPU_MEMORY_UTILIZATION ${GPU_MEMORY_UTILIZATION} is not in (0, ${GMU_CAP}] (0.75 froze a GB10)"
[[ "${MTP_TOKENS}" =~ ^[0-9]+$ ]] && ok "MTP_TOKENS=${MTP_TOKENS}" || bad "MTP_TOKENS must be a non-negative integer"
[[ "${ENGRAM_DISK_OFFLOAD}" == 1 ]] || warn "ENGRAM_DISK_OFFLOAD=0: the n-gram table takes ~20 GiB of the budget; measured slower here"

printf '\nruntime image\n'
if docker image inspect "${IMAGE}" >/dev/null 2>&1; then
  ok "image present: ${IMAGE:0:60}"
  # The flags and parsers start.sh passes, read from the vLLM source in the
  # image rather than assumed. Located without importing vllm, which pulls in
  # vllm._C and so needs the GPU runtime.
  missing="$(docker run --rm --entrypoint sh "${IMAGE}" -c '
    d=$(python3 -c "import importlib.util as u; print(u.find_spec(\"vllm\").submodule_search_locations[0])") || { printf UNREADABLE; exit 0; }
    cd "$d" || exit 0
    for k in engram_config disk_offload index_share_for_mtp_iteration; do
      grep -rqs --include=*.py "$k" engine config || printf "%s " "$k"
    done
    ls models | grep -q "^qwen4" || printf "qwen4-model "
    ls reasoning 2>/dev/null | grep -qi qwen4 || printf "qwen4-reasoning-parser "
    grep -rqsl --include=*.py "qwen4" tool_parsers entrypoints/openai/tool_parsers 2>/dev/null || printf "qwen4-tool-parser "
    printf END' 2>/dev/null || printf 'UNREADABLE')"
  if [[ "${missing}" == "END" ]]; then
    ok "image has the qwen4 model, parsers, MTP index sharing and engram disk offload"
  else
    bad "image is missing: ${missing% END}"
  fi
else
  bad "image not pulled (run: docker pull ${IMAGE})"
fi

printf '\ncheckpoint\n'
repo="$(manifest_field "${MODEL_MANIFEST}" repo)"
revision="$(manifest_field "${MODEL_MANIFEST}" revision)"
snap="$(snapshot_dir "${MODEL_MANIFEST}")"
if [[ ! -d "${snap}" ]]; then
  bad "${repo}: pinned snapshot not in the HF cache (run: ./download.sh)"
elif verify_manifest "${MODEL_MANIFEST}" >/dev/null 2>&1; then
  ok "${repo} @ ${revision:0:12}, sha256 verified"
else
  bad "${repo}: verification failed (run: ./download.sh --verify-only)"
fi

printf '\nGPU tenancy and memory\n'
apps="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)"
if [[ -z "${apps}" ]]; then ok "no other compute process on the GPU"
elif container_running; then warn "GPU in use (by ${CONTAINER_NAME}?): ${apps//$'\n'/; }"
else bad "GPU in use: ${apps//$'\n'/; }"; fi
avail="$(mem_available_bytes)"; need="$(memory_need_bytes)"
what="gmu ${GPU_MEMORY_UTILIZATION} x MemTotal + $(human_bytes "${MEM_HEADROOM_BYTES}") headroom"
if (( avail >= need )); then
  ok "MemAvailable $(human_bytes "${avail}") >= $(human_bytes "${need}") (${what})"
else
  bad "MemAvailable $(human_bytes "${avail}") < $(human_bytes "${need}") (${what})"
  printf '        other containers:\n'
  docker ps --format '        {{.Names}}  {{.Image}}' | grep -v "^        ${CONTAINER_NAME} " || true
  printf '        stop the other model servers or drop the page cache\n'
fi
swap_used="$(awk '/^SwapTotal:/ {t=$2} /^SwapFree:/ {f=$2} END {print (t - f) * 1024}' /proc/meminfo)"
(( swap_used < GIB )) && ok "swap in use $(human_bytes "${swap_used}")" || warn "swap in use $(human_bytes "${swap_used}")"

printf '\nport and disk\n'
if ss -ltn "sport = :${PORT}" 2>/dev/null | grep -q LISTEN; then bad "port ${PORT} is already in use"; else ok "port ${PORT} free"; fi
mkdir -p "${HF_HOME}" "${VLLM_CACHE_HOST}" "${FLASHINFER_CACHE_HOST}" "${TRITON_CACHE_HOST}"
free_disk="$(df --output=avail -B1 "${VLLM_CACHE_HOST}" | tail -1 | tr -d ' ')"
(( free_disk > DISK_RESERVE_BYTES )) && ok "disk free $(human_bytes "${free_disk}")" || bad "disk free $(human_bytes "${free_disk}") < reserve"

printf '\n'
if (( fail )); then printf 'preflight FAILED\n' >&2; exit 1; fi
printf 'preflight passed\n'
