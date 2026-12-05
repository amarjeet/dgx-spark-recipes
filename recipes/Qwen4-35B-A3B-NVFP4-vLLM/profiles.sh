#!/usr/bin/env bash
#
# Shared configuration for the Qwen4-35B-A3B NVFP4 vLLM recipe.
# Sourced by download.sh / preflight.sh / start.sh / stop.sh / status.sh / bench.sh.
# This is the ONLY place the profile table and the storage paths are defined.
#
# Usage:  source profiles.sh          # paths + defaults only
#         select_profile standard     # additionally sets the profile vars
#
# Storage rule: every path is an env-overridable variable whose default is the
# tool's own standard location (CONVENTIONS.md at the repo root). This is a
# DOCKER recipe, so each host-side tree is bind-mounted onto the path the tool
# defaults to inside the container, and no cache env var is set there.

set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_NAME="Qwen4-35B-A3B-NVFP4-vLLM"

# --- storage -----------------------------------------------------------------

HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
VLLM_CACHE_HOST="${VLLM_CACHE_HOST:-${HOME}/.cache/vllm}"
FLASHINFER_CACHE_HOST="${FLASHINFER_CACHE_HOST:-${HOME}/.cache/flashinfer}"
# The whole .triton tree, so triton's own sub-layout applies inside.
TRITON_CACHE_HOST="${TRITON_CACHE_HOST:-${HOME}/.triton}"

OUT_DIR="${OUT_DIR:-${XDG_STATE_HOME:-${HOME}/.local/state}/dgx-spark-recipes/${EXPERIMENT_NAME}}"

# --- checkpoint (pinned; see manifests/) -------------------------------------

# RadixArk's ModelOpt NVFP4 quant of Qwen/Qwen4-35B-A3B: routed experts NVFP4
# (group 16), the n-gram (PLE) embedding FP8, the rest BF16; MTP head included.
MODEL_ID="RadixArk/Qwen4-35B-A3B-NVFP4"
MODEL_MANIFEST="${EXPERIMENT_DIR}/manifests/nvfp4.json"

# --- runtime -----------------------------------------------------------------

# vllm/vllm-openai:qwen4 (arm64), vLLM 0.1.dev26393+gf247de72b, pulled
# 2026-12-04. Qwen4 support is not in a vLLM release yet (PR #71659), and the
# tag is mutable, so pin the digest -- the same one tonyd2wild's Spark repo ran.
IMAGE="${IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8016}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b-a3b}"
# "no": after a memory kill on GB10 nothing should relaunch the load behind your back.
RESTART_POLICY="${RESTART_POLICY:-no}"

# MTP draft tokens from the checkpoint's own MTP layer. 1 is fastest on GB10
# (measured 47 tok/s single-stream; upstream's 3 gives ~35). 0 disables it.
MTP_TOKENS="${MTP_TOKENS:-1}"
# 1: the 10M-row n-gram (PLE) table is read on demand from the checkpoint files
# in the HF cache instead of being held in memory. Measured faster here, and it
# frees ~20 GiB of unified memory. 0 keeps it resident (needs gmu ~0.68).
ENGRAM_DISK_OFFLOAD="${ENGRAM_DISK_OFFLOAD:-1}"

# gpu-memory-utilization, and the ceiling preflight/start refuse to exceed:
# 0.75 hard-froze a GB10 (tonyd2wild); 0.62 is what was measured here.
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.62}"
GMU_CAP="${GMU_CAP:-0.68}"
MEM_HEADROOM_BYTES="${MEM_HEADROOM_BYTES:-6442450944}"   # 6 GiB on top of gmu x MemTotal
KILL_FLOOR_GIB="${KILL_FLOOR_GIB:-4}"
DISK_RESERVE_BYTES="${DISK_RESERVE_BYTES:-10737418240}"  # 10 GiB

ACTIVE_PROFILE_FILE="${OUT_DIR}/active-profile"
LOG_FILE="${OUT_DIR}/events.log"

DEFAULT_PROFILE="standard"

# select_profile NAME
#   standard   262,144 window, 8 sequences. The measured configuration.
#   max        1,048,576 window (native), 4 sequences. Same memory: the fp8 KV
#              pool at gmu 0.62 holds ~3.57M tokens (only 10 of 40 layers keep KV).
select_profile() {
  PROFILE="${1:-${DEFAULT_PROFILE}}"
  case "${PROFILE}" in
    standard) MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}";  MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}" ;;
    max)      MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"; MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}" ;;
    *)
      printf 'error: unknown profile %q (standard|max)\n' "${PROFILE}" >&2
      return 1
      ;;
  esac
  KV_CACHE_DTYPE=fp8   # nvfp4 KV fails on sm_12x in this image (cake_qsa_nvfp4 missing)
  export PROFILE MAX_MODEL_LEN MAX_NUM_SEQS KV_CACHE_DTYPE
}

# --- shared helpers ----------------------------------------------------------

GIB=1073741824
mem_available_bytes() { awk '/^MemAvailable:/ {print $2 * 1024; exit}' /proc/meminfo; }
mem_total_bytes()     { awk '/^MemTotal:/ {print $2 * 1024; exit}' /proc/meminfo; }

human_bytes() {
  local n="$1" sign=''
  if [[ "${n}" == -* ]]; then sign='-'; n="${n#-}"; fi
  printf '%s%s' "${sign}" "$(numfmt --to=iec-i --round=nearest --format='%.1f' --suffix=B "${n}" 2>/dev/null || printf '%s' "${n}")"
}

log_event() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

require_aarch64() {
  [[ "$(uname -m)" == "aarch64" ]] || {
    printf 'error: this recipe requires aarch64 GB10 (found %s)\n' "$(uname -m)" >&2
    return 1
  }
}

container_running() { docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; }
container_exists()  { docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; }

# gmu_ok -- GPU_MEMORY_UTILIZATION is a number in (0, GMU_CAP].
gmu_ok() {
  python3 -c "import sys; g=float(sys.argv[1]); sys.exit(0 if 0 < g <= float(sys.argv[2]) else 1)" \
    "${GPU_MEMORY_UTILIZATION}" "${GMU_CAP}" 2>/dev/null
}

# manifest_field MANIFEST KEY -- one top-level field of a manifest.
manifest_field() {
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"
}

# snapshot_dir MANIFEST -- where the pinned revision sits in the HF cache.
snapshot_dir() {
  local repo revision
  repo="$(manifest_field "$1" repo)"
  revision="$(manifest_field "$1" revision)"
  printf '%s/hub/models--%s/snapshots/%s' "${HF_HOME}" "${repo//\//--}" "${revision}"
}

# Checksum-verify a manifest's files against the HF cache snapshot, skipping the
# slow re-hash when nothing has changed since the last pass (path, size, mtime).
# FORCE_VERIFY=1 always re-hashes.
verify_manifest() {
  local manifest="$1" stamp fingerprint
  stamp="${OUT_DIR}/verified-$(basename "${manifest}" .json).stamp"
  fingerprint="$(python3 - "${manifest}" "$(snapshot_dir "${manifest}")" <<'PYEOF'
import json, os, sys
manifest, root = sys.argv[1], sys.argv[2]
rows = []
for item in json.load(open(manifest))["files"]:
    try:
        st = os.stat(os.path.join(root, item["path"]))
    except FileNotFoundError:
        print("MISSING"); raise SystemExit(0)
    rows.append(f'{item["path"]}:{st.st_size}:{int(st.st_mtime)}')
print("|".join(rows))
PYEOF
)"
  if [[ "${FORCE_VERIFY:-0}" != "1" && "${fingerprint}" != "MISSING" \
        && -f "${stamp}" && "$(cat "${stamp}")" == "${fingerprint}" ]]; then
    return 0
  fi
  HF_HOME="${HF_HOME}" python3 "${EXPERIMENT_DIR}/scripts/download_snapshot.py" \
    --manifest "${manifest}" --hf-home "${HF_HOME}" --verify-only
  mkdir -p "${OUT_DIR}"
  printf '%s' "${fingerprint}" >"${stamp}"
}

# HF_TOKEN if exported, else the token file "hf auth login" writes. The repo is
# public, but anonymous downloads were throttled to ~10 KiB/s per file here.
resolve_hf_token() {
  if [[ -z "${HF_TOKEN:-}" ]]; then
    local token_file="${HF_TOKEN_PATH:-${HF_HOME}/token}"
    [[ -r "${token_file}" ]] && HF_TOKEN="$(tr -d '[:space:]' <"${token_file}")"
  fi
  export HF_TOKEN="${HF_TOKEN:-}"
}

# memory_need_bytes -- MemAvailable start.sh needs now: vLLM refuses unless
# gmu x MemTotal is free; add the headroom for the OS.
memory_need_bytes() {
  python3 -c "print(int(${GPU_MEMORY_UTILIZATION} * $(mem_total_bytes)) + ${MEM_HEADROOM_BYTES})"
}
