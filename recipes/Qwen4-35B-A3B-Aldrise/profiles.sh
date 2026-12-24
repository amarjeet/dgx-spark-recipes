#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Shared configuration for Qwen4-35B-A3B on the ALDRISE engine. Sourced by every
# other script; the only place paths, pins, the profile table and helpers live.
#
# Usage:  source profiles.sh            # paths + defaults only
#         select_profile native         # or vision
#
# Storage rule (CONVENTIONS.md): every path is an env-overridable variable whose
# default is the tool's own standard location. Nothing heavy is in this directory.
set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_NAME="Qwen4-35B-A3B-Aldrise"

# --- storage -----------------------------------------------------------------
HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
# Upstream's own variable and default. Real files, not hub-cache symlinks: the
# asset check refuses a sidecar whose real path is outside this directory.
QUANT_CAL="${QUANT_CAL:-${HOME}/.cache/aldrise/v8/quant_cal}"
SRC_ROOT="${SRC_ROOT:-${HOME}/src}"
OUT_DIR="${OUT_DIR:-${XDG_STATE_HOME:-${HOME}/.local/state}/dgx-spark-recipes/${EXPERIMENT_NAME}}"

# --- engine (pinned commit; tag v8.3.1) ----------------------------------------
FORK_REPO="${FORK_REPO:-https://github.com/Aldrise/aldrise-qwen4-spark.git}"
FORK_COMMIT="${FORK_COMMIT:-4fb6cde15ec3935744b2760e00cbd273bfcbf9da}"
FORK_DIR="${FORK_DIR:-${SRC_ROOT}/aldrise-qwen4-spark-${FORK_COMMIT:0:7}}"
BIN_DIR="${BIN_DIR:-${FORK_DIR}/build}"
CUDA_PATH="${CUDA_PATH:-/usr/local/cuda}"

# --- weights (pinned; see manifests/) -----------------------------------------
# The checkpoint the vLLM recipe serves. Upstream pins 7d83fac3; this revision
# differs only in shards 10 and 11 (the 12/07 MTP head, which this engine does
# not use) and in tokenizer/template files.
MODEL_MANIFEST="${EXPERIMENT_DIR}/manifests/nvfp4.json"
SIDECAR_MANIFEST="${EXPERIMENT_DIR}/manifests/sidecars.json"
# Routed-expert pair: osaq295 (upstream's default), osaq10 or mip1.
MOE_VARIANT="${MOE_VARIANT:-osaq295}"

# --- serving -------------------------------------------------------------------
# Localhost by default: no API key, any web origin is allowed, and both servers
# open whatever URL or path an image part names.
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8017}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b-a3b}"
MAX_CTX="${MAX_CTX:-1048576}"
MAX_BATCH="${MAX_BATCH:-8}"
CPUS="${CPUS:-5-9,15-19}"                      # the Cortex-X925 cores, upstream's choice

# Precision. Upstream's defaults. The report of stray Chinese words (upstream
# issue 22) went away with KV_DTYPE=bf16 DENSE_KEEP_OUT=3 MOE_DECODE_THINKING_ONLY=0.
KV_DTYPE="${KV_DTYPE:-fp8}"
MOE_DECODE_TOPK="${MOE_DECODE_TOPK:-12}"
MOE_DECODE_THINKING_ONLY="${MOE_DECODE_THINKING_ONLY:-$(( MOE_DECODE_TOPK == 12 ))}"
DENSE_KEEP_OUT="${DENSE_KEEP_OUT:-0}"
# 1-bit first pass over the LM head plus a 32K hot vocabulary (upstream's default since V8.3).
HOT32K="${HOT32K:-1}"
# Expert cap while two or more streams decode; one stream is not affected.
BATCH_ECAP="${BATCH_ECAP:-36}"
BATCH_ECAP_OUTER="${BATCH_ECAP_OUTER:-4}"

# vision profile only: the runtime image, the digest the vLLM recipe pins.
IMAGE="${IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}"
ENGINE_CONTAINER="${ENGINE_CONTAINER:-qwen4-aldrise-engine}"
HTTP_CONTAINER="${HTTP_CONTAINER:-qwen4-aldrise-http}"

# --- memory ----------------------------------------------------------------------
# An exhausted unified pool hangs a GB10 with no OOM, so a start needs NEED_GIB
# of MemAvailable and scripts/memwatch.sh SIGKILLs the server under the floor.
NEED_GIB="${NEED_GIB:-90}"
KILL_FLOOR_GIB="${KILL_FLOOR_GIB:-5}"
DISK_RESERVE_BYTES="${DISK_RESERVE_BYTES:-10737418240}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-600}"

STATE_FILE="${OUT_DIR}/running.env"              # PROFILE, RUNTIME_DIR, pids (native)
DEFAULT_PROFILE="native"

# select_profile NAME
#   native   C++ HTTP server, two host processes, text + images
#   vision   Python HTTP server, two containers, text + images
select_profile() {
  PROFILE="${1:-${DEFAULT_PROFILE}}"
  case "${PROFILE}" in
    native|vision) ;;
    *) printf 'error: unknown profile %q (native|vision)\n' "${PROFILE}" >&2; return 2 ;;
  esac
  case "${MOE_VARIANT}" in
    osaq10)  W13=q4_qtip_w13_w21_osaq10_tp1.bin; W2=q4_qtip_w2_w21_osaq10_tp1.bin ;;
    osaq295) W13=q4_qtip_w13_osaq295_tp1.bin;    W2=q4_qtip_w2_osaq295_tp1.bin ;;
    mip1)    W13=q4_qtip_w13_mip1_266b_tp1.bin;  W2=q4_qtip_w2_mip1_268b_tp1.bin ;;
    *) printf 'error: MOE_VARIANT is osaq295, osaq10 or mip1, not %q\n' "${MOE_VARIANT}" >&2; return 2 ;;
  esac
  case "${KV_DTYPE}" in
    fp8) MIRROR=0 ;;
    bf16) MIRROR="${MIRROR:-1}" ;;
    *) printf 'error: KV_DTYPE is fp8 or bf16\n' >&2; return 2 ;;
  esac
  [[ "${MOE_DECODE_TOPK}" == 8 || "${MOE_DECODE_TOPK}" == 12 ]] || { printf 'error: MOE_DECODE_TOPK is 8 or 12\n' >&2; return 2; }
  [[ "${HOT32K}" == 0 || "${HOT32K}" == 1 ]] || { printf 'error: HOT32K is 0 or 1\n' >&2; return 2; }
  [[ "${DENSE_KEEP_OUT}" =~ ^[0-5]$ ]] || { printf 'error: DENSE_KEEP_OUT is 0 to 5\n' >&2; return 2; }
}

# --- helpers -----------------------------------------------------------------------
GIB=1073741824
mem_available_bytes() { awk '/^MemAvailable:/ {print $2 * 1024; exit}' /proc/meminfo; }
gib() { awk -v b="$1" 'BEGIN {printf "%.1f GiB", b / 1073741824}'; }
manifest_field() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }
model_dir() {
  local repo; repo="$(manifest_field "${MODEL_MANIFEST}" repo)"
  printf '%s/hub/models--%s/snapshots/%s' "${HF_HOME}" "${repo//\//--}" "$(manifest_field "${MODEL_MANIFEST}" revision)"
}
probe_host() { [[ "${HOST}" == 0.0.0.0 ]] && printf 127.0.0.1 || printf '%s' "${HOST}"; }

resolve_hf_token() {
  local f="${HF_TOKEN_PATH:-${HF_HOME}/token}"
  if [[ -z "${HF_TOKEN:-}" && -r "${f}" ]]; then HF_TOKEN="$(tr -d '[:space:]' <"${f}")"; fi
  export HF_TOKEN="${HF_TOKEN:-}"
}

# pid_is PID EXE -- PID is alive and runs EXE, so a recycled pid is never signalled.
pid_is() { [[ -n "${1:-}" && "$(readlink "/proc/$1/exe" 2>/dev/null)" == "$(realpath -m "$2")" ]]; }
container_up() { [[ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" == true ]]; }

# running_profile -- prints native or vision if either part of one is up.
running_profile() {
  local ENG_PID="" HTTP_PID="" PROFILE="" RUNTIME_DIR=""
  # shellcheck disable=SC1090
  if [[ -f "${STATE_FILE}" ]]; then source "${STATE_FILE}"; fi
  if pid_is "${ENG_PID}" "${BIN_DIR}/q4_engine" || pid_is "${HTTP_PID}" "${BIN_DIR}/q4_http"; then printf native; return; fi
  if container_up "${ENGINE_CONTAINER}" || container_up "${HTTP_CONTAINER}"; then printf vision; fi
}

# Sidecar hashes, stamped by (path, size, mtime) so a restart does not re-hash 34 GiB.
verify_sidecars() {
  local stamp="${OUT_DIR}/verified-sidecars-${MOE_VARIANT}.stamp" now
  now="$(python3 -B "${EXPERIMENT_DIR}/scripts/download_sidecars.py" --manifest "${SIDECAR_MANIFEST}" --dest "${QUANT_CAL}" \
      --variants "${MOE_VARIANT}" --list | while read -r p _; do stat -c '%n:%s:%Y' "${QUANT_CAL}/${p}" 2>/dev/null || echo MISSING; done)"
  [[ "${now}" != *MISSING* ]] || return 1
  if [[ "${FORCE_VERIFY:-0}" != 1 && -f "${stamp}" && "$(cat "${stamp}")" == "${now}" ]]; then return 0; fi
  python3 -B "${EXPERIMENT_DIR}/scripts/download_sidecars.py" --manifest "${SIDECAR_MANIFEST}" --dest "${QUANT_CAL}" \
      --variants "${MOE_VARIANT}" --verify-only || return 1
  mkdir -p "${OUT_DIR}"; printf '%s\n' "${now}" >"${stamp}"
}
