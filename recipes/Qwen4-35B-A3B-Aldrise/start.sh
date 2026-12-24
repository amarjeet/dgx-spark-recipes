#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Serve Qwen4-35B-A3B with the ALDRISE engine on one DGX Spark.
#
#   ./start.sh [restart] [native|vision]
#
#   ./start.sh                   native: C++ server, host processes
#   ./start.sh vision            Python server, containers
#   ./start.sh restart vision    replace whichever profile is running
#   DRY_RUN=1 ./start.sh vision  print the two commands, start nothing
#
# Both use one port and one model name. Engine flags and settings are upstream's
# launchers' (scripts/start_aldrise_v82_native.sh, start_aldrise_v8.sh, Apache-2.0).
# Any Q4_* variable in the environment overrides unified_decode.env.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"
MODE=start; WANT=""
for a in "$@"; do case "${a}" in
  restart) MODE=restart ;;
  -h|--help) sed -n '4,17p' "$0" | sed 's/^# \?//'; exit 0 ;;
  *) WANT="${a}" ;;
esac; done
select_profile "${WANT:-${DEFAULT_PROFILE}}"
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

if [[ "${DRY_RUN:-0}" != 1 ]]; then
  if [[ "${MODE}" == restart ]]; then
    STATIC_ONLY=1 "${EXPERIMENT_DIR}/preflight.sh" "${PROFILE}" || die 'nothing was changed'
    "${EXPERIMENT_DIR}/stop.sh"
  fi
  "${EXPERIMENT_DIR}/preflight.sh" "${PROFILE}" || die 'not started'
fi

MODEL="$(model_dir)"; CAL="${QUANT_CAL}"; BIN="${BIN_DIR}"
if [[ "${PROFILE}" == vision ]]; then
  MODEL="/hf/${MODEL#"${HF_HOME}/hub/"}"; CAL=/cal; BIN=/engine
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then RUNTIME_DIR=/dev/shm/aldrise-qwen4.DRYRUN
else
  mkdir -p "${OUT_DIR}/logs"
  RUNTIME_DIR="$(mktemp -d /dev/shm/aldrise-qwen4.XXXXXXXX)"      # socket and settings only
  cp "${QUANT_CAL}/q4_lt_algos_sm121.bin" "${RUNTIME_DIR}/"
fi
SOCK="${RUNTIME_DIR}/engine.sock"

# unified_decode.env, its /release/ paths pointed at the sidecars, then the
# caller's Q4_* on top. Values hold no spaces or quotes.
declare -A SETTINGS=()
while IFS='=' read -r k v; do [[ "${k}" == Q4_* ]] && SETTINGS["${k}"]="${v/#\/release\//${CAL}/}"; done \
  < <(sed 's/^export //' "${FORK_DIR}/unified_decode.env")
SETTINGS[Q4_RC20_FP8_QSA]="${MIRROR}"
SETTINGS[Q4_W82_FUSED_SHORTLIST]=1
while IFS='=' read -r k v; do SETTINGS["${k}"]="${v}"; done < <(env | grep -E '^Q4_[A-Za-z0-9_]+=' || true)

D="${CAL}/aldrise_q4_dspark24_v20"
ENGINE=(taskset -c "${CPUS}" "${BIN}/q4_engine"
  --model "${MODEL}" --cache-dir "${RUNTIME_DIR}" --tp 1 --threads 10
  --max-ctx "${MAX_CTX}" --max-batch "${MAX_BATCH}" --prefill-chunk 8192
  --dense-mode fp8 --no-qtip-short-prefill --dense-qtip "${CAL}/q4_dense_qtip_allk7_tp1.bin"
  --gdn-treewy --ple-4bit "${CAL}/q4_ple_4bit_tp1.bin" --disagg-nvfp4-prefill --moe-qtip-safe25b
  --moe-qtip-w13 "${CAL}/${W13}" --moe-qtip-w2 "${CAL}/${W2}"
  --judge-max-bridges 0 --l2-pin --cuda-graph --rsm standard
  --batch-ecap "${BATCH_ECAP}" --batch-ecap-outer "${BATCH_ECAP_OUTER}"
  --dspark16-3bit --dspark-bs 24 --tree-mode dtfork
  --sam-lib "${BIN}/libdual_sam_v2.so" --sam-bypass-m 160 --sam-min-match 9
  --template-sam-corpus "${CAL}/q4_slot_sam_corpus_v4_clean.ssam3"
  --moe-decode-topk "${MOE_DECODE_TOPK}" --prefix-cache --kv-dtype "${KV_DTYPE}" --dense-qtip-keep-out "${DENSE_KEEP_OUT}"
  --lm-cert-pca32 "${CAL}/q4_lm_cert_pca32.bin" --v8-tree-fill 1 --draft-temp-cap 0.55
  --no-auto-0tv --temp 0 --dspark16-dir "${D}_deep_98k_q3" --dspark-2pass 0
  --dspark-pool "cpp=${D}_deep_98k_q3,web=${D}_webpy_98k_q3,py=${D}_webpy_98k_q3,prose=${D}_think_98k_q3,go=${D}_go_98k_q3"
  --tree-m 16 --sam-graft-min-match 3 --template-sam-bypass-run 10 --template-sam-bypass-m 24)
(( MOE_DECODE_THINKING_ONLY )) && ENGINE+=(--moe-decode-thinking-only)
(( HOT32K )) && ENGINE+=(--lm-pass1-1bit --lm-hot-vocab "${CAL}/vocab_q4_32768_hot.bin")
ENGINE+=(--ipc-sock "${SOCK}")
HTTP_ARGS=(--ipc-sock "${SOCK}" --tokenizer "${MODEL}" --max-ctx "${MAX_CTX}"
  --served-model-name "${SERVED_MODEL_NAME}" --default-rsm standard --max-batch "${MAX_BATCH}"
  --host "${HOST}" --port "${PORT}")

if [[ "${PROFILE}" == native ]]; then
  ENV_ARGS=(); for k in "${!SETTINGS[@]}"; do ENV_ARGS+=("${k}=${SETTINGS[$k]}"); done
  ENGINE=(env "${ENV_ARGS[@]}" "${ENGINE[@]}")
  HTTP=(taskset -c "${CPUS}" "${BIN}/q4_http" "${HTTP_ARGS[@]}")
else
  COMMON=(-d --pull=never --network host --ipc host --gpus all --init --restart no
    -u "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
    -v "${HF_HOME}/hub:/hf:ro" -v "${RUNTIME_DIR}:${RUNTIME_DIR}" --entrypoint /usr/bin/env)
  ENGINE=(docker run --name "${ENGINE_CONTAINER}" "${COMMON[@]}" --ulimit memlock=-1:-1 --env-file "${RUNTIME_DIR}/engine.env"
    -v "${QUANT_CAL}:/cal:ro" -v "${BIN_DIR}:/engine:ro" "${IMAGE}" "${ENGINE[@]}")
  HTTP=(docker run --name "${HTTP_CONTAINER}" "${COMMON[@]}" -v "${FORK_DIR}/server:/server:ro"
    -e Q4_REQUIRE_VISION_GPU=1 -e Q4_PRELOAD_VISION=1 "${IMAGE}"
    taskset -c "${CPUS}" python3 -Bu /server/server_ipc.py --preload-vision "${HTTP_ARGS[@]}")
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${ENGINE[@]}"; printf '\n\n'; printf '%q ' "${HTTP[@]}"; printf '\n'; exit 0; fi

ELOG="${OUT_DIR}/logs/engine.log"; HLOG="${OUT_DIR}/logs/http.log"
for f in "${ELOG}" "${HLOG}"; do if [[ -s "${f}" ]]; then mv "${f}" "${f%.log}-previous.log"; fi; done
save_state() { printf 'PROFILE=%s\nRUNTIME_DIR=%s\nENG_PID=%s\nHTTP_PID=%s\n' "${PROFILE}" "${RUNTIME_DIR}" "${ENG_PID:-}" "${HTTP_PID:-}" >"${STATE_FILE}"; }
ready=0
cleanup() {
  (( ready )) && return
  [[ "${PROFILE}" == vision ]] && for c in "${ENGINE_CONTAINER}" "${HTTP_CONTAINER}"; do docker logs "${c}" 2>&1 | tail -40 >&2 || true; done
  [[ "${PROFILE}" == native ]] && tail -qn 40 "${ELOG}" "${HLOG}" >&2 2>/dev/null
  "${EXPERIMENT_DIR}/stop.sh" >&2 || true
}
trap cleanup EXIT
launch() {  # launch LOG CMD...  -- sets LAUNCHED to the pid (native)
  local log="$1"; shift
  if [[ "${PROFILE}" == native ]]; then setsid nohup "$@" </dev/null >"${log}" 2>&1 & LAUNCHED=$!
  else "$@" >/dev/null; LAUNCHED=""; fi
}
began=${SECONDS}
if [[ "${PROFILE}" == vision ]]; then
  docker rm "${ENGINE_CONTAINER}" "${HTTP_CONTAINER}" >/dev/null 2>&1 || true     # stopped leftovers; running ones failed preflight
  for k in "${!SETTINGS[@]}"; do printf '%s=%s\n' "${k}" "${SETTINGS[$k]}"; done >"${RUNTIME_DIR}/engine.env"
fi
launch "${ELOG}" "${ENGINE[@]}"; ENG_PID="${LAUNCHED}"; save_state
setsid nohup bash "${EXPERIMENT_DIR}/scripts/memwatch.sh" </dev/null >"${OUT_DIR}/logs/memwatch.log" 2>&1 &

alive() {
  if [[ "${PROFILE}" == native ]]; then kill -0 "$1" 2>/dev/null; else container_up "$2"; fi
}
printf 'loading the engine (log: %s)\n' "$([[ "${PROFILE}" == native ]] && printf '%s' "${ELOG}" || printf 'docker logs %s' "${ENGINE_CONTAINER}")"
until [[ -S "${SOCK}" ]]; do
  alive "${ENG_PID}" "${ENGINE_CONTAINER}" || die "the engine exited while loading (see also ${OUT_DIR}/logs/memwatch.log)"
  (( SECONDS - began < WAIT_TIMEOUT )) || die "engine not ready after ${WAIT_TIMEOUT}s"
  sleep 1
done
launch "${HLOG}" "${HTTP[@]}"; HTTP_PID="${LAUNCHED}"; save_state
until curl --noproxy '*' -fsS --max-time 3 "http://$(probe_host):${PORT}/health" >/dev/null 2>&1; do
  alive "${HTTP_PID}" "${HTTP_CONTAINER}" || die 'the HTTP server exited'
  alive "${ENG_PID}" "${ENGINE_CONTAINER}" || die 'the engine exited'
  (( SECONDS - began < WAIT_TIMEOUT )) || die "HTTP server not ready after ${WAIT_TIMEOUT}s"
  sleep 0.5
done
ready=1
# The weights are in GPU memory now; their page cache is dead weight on one pool.
python3 - "$(model_dir)" "${QUANT_CAL}" <<'PY'
import os, sys
for root in sys.argv[1:]:
    for d, _, names in os.walk(root):
        for n in names:
            try:
                fd = os.open(os.path.join(d, n), os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
            except OSError:
                pass
PY
printf 'ready after %ss: %s at http://%s:%s/v1, model %s, MemAvailable %s\n' "$(( SECONDS - began ))" \
  "${PROFILE}" "${HOST}" "${PORT}" "${SERVED_MODEL_NAME}" "$(gib "$(mem_available_bytes)")"
