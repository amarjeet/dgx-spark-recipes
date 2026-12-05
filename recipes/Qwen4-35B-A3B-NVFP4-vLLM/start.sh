#!/usr/bin/env bash
#
# Serve Qwen4-35B-A3B (RadixArk NVFP4) with vLLM and MTP on the DGX Spark.
#
# The configuration that won a vLLM vs SGLang bake-off on this host (README,
# Measurements). The checkpoint is the pinned revision, loaded offline from the
# shared HF cache (HF_HUB_OFFLINE=1, so a missing snapshot fails fast instead of
# downloading); the image is pinned by digest; the vLLM/flashinfer/triton caches
# are the shared defaults, so a restart does not re-JIT. While it waits for
# /health it kills the container if MemAvailable falls under KILL_FLOOR_GIB.
#
# Usage: ./start.sh [standard|max]
#        MTP_TOKENS=0 ./start.sh               # no speculative decoding
#        DRY_RUN=1 ./start.sh max              # print the docker command and exit
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"
select_profile "${1:-${DEFAULT_PROFILE}}"

mkdir -p "${OUT_DIR}" "${HF_HOME}" "${VLLM_CACHE_HOST}" "${FLASHINFER_CACHE_HOST}" "${TRITON_CACHE_HOST}"
resolve_hf_token

gmu_ok || {
  printf 'error: GPU_MEMORY_UTILIZATION=%s is not in (0, %s]. 0.75 hard-froze a GB10;\n' "${GPU_MEMORY_UTILIZATION}" "${GMU_CAP}" >&2
  printf '       an out-of-memory there hangs the box until a power cycle.\n' >&2
  exit 1
}

MODEL_REVISION="$(manifest_field "${MODEL_MANIFEST}" revision)"

# Mount each host tree onto the tool's own in-container default, so no cache
# environment variable is needed inside.
DOCKER_ARGS=(
  --name "${CONTAINER_NAME}" --detach
  --restart "${RESTART_POLICY}"
  --gpus all --ipc host
  --ulimit memlock=-1 --ulimit stack=67108864
  -p "${HOST}:${PORT}:8000"
  -e HF_HUB_OFFLINE=1
  -e HF_TOKEN="${HF_TOKEN}"
  -e VLLM_USE_RUST_FRONTEND=1
  -v "${HF_HOME}:/root/.cache/huggingface"
  -v "${VLLM_CACHE_HOST}:/root/.cache/vllm"
  -v "${FLASHINFER_CACHE_HOST}:/root/.cache/flashinfer"
  -v "${TRITON_CACHE_HOST}:/root/.triton"
)

# --trust-remote-code: the tokenizer is Python in the checkpoint
# (tokenization_qwen4.py), which is pinned and sha256-checked in the manifest.
# The model must be the first positional argument in this vLLM build.
VLLM_ARGS=(
  "${MODEL_ID}"
  --revision "${MODEL_REVISION}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --host 0.0.0.0 --port 8000
  --trust-remote-code
  --tensor-parallel-size 1
  --enable-prefix-caching
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --kv-cache-dtype "${KV_CACHE_DTYPE}"
  --reasoning-parser qwen4
  --enable-auto-tool-choice --tool-call-parser qwen4
)
if (( MTP_TOKENS > 0 )); then
  VLLM_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS},\"index_share_for_mtp_iteration\":true}")
fi
[[ "${ENGRAM_DISK_OFFLOAD}" == 1 ]] && VLLM_ARGS+=(--engram-config '{"disk_offload":true}')

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf 'docker run'
  for a in "${DOCKER_ARGS[@]}" "${IMAGE}" "${VLLM_ARGS[@]}"; do
    case "${a}" in HF_TOKEN=*) printf ' %q' "HF_TOKEN=<redacted>" ;; *) printf ' %q' "${a}" ;; esac
  done
  printf '\n'; exit 0
fi

[[ -d "$(snapshot_dir "${MODEL_MANIFEST}")" ]] || {
  printf 'error: pinned snapshot missing. Run ./download.sh first.\n' >&2; exit 1; }
docker image inspect "${IMAGE}" >/dev/null 2>&1 || {
  printf 'error: image not pulled. Run: docker pull %s\n' "${IMAGE}" >&2; exit 1; }
if container_exists; then docker rm -f "${CONTAINER_NAME}" >/dev/null; fi

# GB10 page-cache trap: clean page cache counts against unified memory until
# the kernel reclaims it. Drop it once (clean pages only), when passwordless
# sudo is available.
sync
if sudo -n true 2>/dev/null; then echo 1 | sudo tee /proc/sys/vm/drop_caches >/dev/null; fi

need="$(memory_need_bytes)"; avail="$(mem_available_bytes)"
if (( avail < need )); then
  printf 'error: MemAvailable %s < %s needed. Run ./preflight.sh %s for the breakdown.\n' \
    "$(human_bytes "${avail}")" "$(human_bytes "${need}")" "${PROFILE}" >&2
  exit 1
fi

log_event "launching ${PROFILE} len=${MAX_MODEL_LEN} seqs=${MAX_NUM_SEQS} gmu=${GPU_MEMORY_UTILIZATION} mtp=${MTP_TOKENS} engram_disk=${ENGRAM_DISK_OFFLOAD}" >>"${LOG_FILE}"
docker run "${DOCKER_ARGS[@]}" "${IMAGE}" "${VLLM_ARGS[@]}" >/dev/null
printf '%s' "${PROFILE}" >"${ACTIVE_PROFILE_FILE}"
printf 'started %s (%s)\n' "${CONTAINER_NAME}" "${PROFILE}"

printf 'waiting for http://127.0.0.1:%s/health (about 2 min warm, longer on a cold JIT cache)\n' "${PORT}"
floor=$(( KILL_FLOOR_GIB * GIB )); low="$(mem_available_bytes)"; t0=$SECONDS
while ! curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
  avail="$(mem_available_bytes)"; (( avail < low )) && low="${avail}"
  if (( avail < floor )); then
    docker logs --tail 3000 "${CONTAINER_NAME}" >"${OUT_DIR}/last-container.log" 2>&1 || true
    docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    log_event "KILLED ${PROFILE}: MemAvailable $(human_bytes "${avail}") under ${KILL_FLOOR_GIB} GiB" >>"${LOG_FILE}"
    printf '\nKILLED: MemAvailable %s under the %s GiB floor. Lower GPU_MEMORY_UTILIZATION and retry.\n' \
      "$(human_bytes "${avail}")" "${KILL_FLOOR_GIB}" >&2
    rm -f "${ACTIVE_PROFILE_FILE}"; exit 2
  fi
  if ! container_running; then
    printf '\nvLLM exited before becoming ready:\n' >&2
    docker logs --tail 60 "${CONTAINER_NAME}" >&2 || true
    rm -f "${ACTIVE_PROFILE_FILE}"; exit 1
  fi
  printf '  %4ds  MemAvailable %s (low %s)\n' $(( SECONDS - t0 )) "$(human_bytes "${avail}")" "$(human_bytes "${low}")"
  sleep 5
done
avail="$(mem_available_bytes)"; (( avail < low )) && low="${avail}"
log_event "ready ${PROFILE} after $(( SECONDS - t0 ))s, MemAvailable low $(human_bytes "${low}"), now $(human_bytes "$(mem_available_bytes)")" >>"${LOG_FILE}"
printf '\nready after %ss.  http://127.0.0.1:%s/v1   model: %s\n' $(( SECONDS - t0 )) "${PORT}" "${SERVED_MODEL_NAME}"
printf 'MemAvailable now %s, lowest during start %s\n' "$(human_bytes "$(mem_available_bytes)")" "$(human_bytes "${low}")"
docker logs "${CONTAINER_NAME}" 2>&1 | grep -E 'GPU KV cache size|Maximum concurrency' | tail -1 | sed 's/^.*\] /  /' || true
printf 'checks: ./scripts/sanity.py chat    stop: ./stop.sh\n'
