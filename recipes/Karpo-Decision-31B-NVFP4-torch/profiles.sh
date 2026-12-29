#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 amarjeet
#
# Shared configuration for Karpo Decision 31B (MachinePulse), NVFP4, on
# upstream's own PyTorch server. Sourced by every script here -- the ONLY place
# paths, the budget and helpers are defined.
#
# Storage rule: every path is an env-overridable variable whose default is the
# tool's own standard location (CONVENTIONS.md). This is a NATIVE recipe, so
# the weights are in HF_HOME, Triton's kernels in ~/.triton and uv's packages in
# ~/.cache/uv with nothing exported. The one exception is TORCHINDUCTOR_CACHE_DIR,
# explained below.
#
# This recipe is built to run BESIDE the Qwen4 ALDRISE server, not instead of
# it. Its memory guards are set to give way first: see "co-tenancy" below.

set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Pinned rather than derived from the directory name, so OUT_DIR does not move
# if the recipe is cloned or renamed.
EXPERIMENT_NAME="Karpo-Decision-31B-NVFP4-torch"

# --- storage -----------------------------------------------------------------

HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
OUT_DIR="${OUT_DIR:-${XDG_STATE_HOME:-${HOME}/.local/state}/dgx-spark-recipes/${EXPERIMENT_NAME}}"

# pyproject.toml and uv.lock live here; the venv is several GB of torch and
# lives outside the recipe (CONVENTIONS.md, VENV).
VENV="${VENV:-${HOME}/venvs/karpo-decision}"
PYTHON="${VENV}/bin/python"

# torch.compile's default is /tmp/torchinductor_$USER, which a reboot empties.
# That is not only slow: the compiler picks each kernel's configuration by
# timing it, and with NVFP4 another pick changes about 4% of the answers
# (upstream's model card). A cache that persists keeps answers repeatable.
TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${HOME}/.cache/karpo-decision/torchinductor}"

# --- model -------------------------------------------------------------------

MODEL_ID="${MODEL_ID:-MachinePulseAI/karpo-decision-31B-NVFP4}"
MANIFEST="${MANIFEST:-${EXPERIMENT_DIR}/manifests/nvfp4.json}"
# Pinned. The revision is the manifest's, so the two cannot disagree.
MODEL_REVISION="${MODEL_REVISION:-$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["revision"])' "${MANIFEST}")}"
MODEL_PATH="${HF_HOME}/hub/models--${MODEL_ID//\//--}"
SNAPSHOT_DIR="${MODEL_PATH}/snapshots/${MODEL_REVISION}"
MODEL_TOTAL_BYTES="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["total_bytes"])' "${MANIFEST}")"

SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-karpo-decision-31b}"

# --- runtime -----------------------------------------------------------------

# Localhost by default: the server has no API key. HOST=0.0.0.0 opens it.
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8019}"

# Longest sequence, and (through server/serve.py) the most tokens in one
# forward pass. A longer request is split by questions; one question that does
# not fit with its state is refused with a 422. The biggest lever on memory.
MAX_LENGTH="${MAX_LENGTH:-16384}"
# Upstream's Triton kernel for the global attention layers: 22% faster at 13k
# tokens here, the same on short requests. 0 turns it off.
TRITON_ATTENTION="${TRITON_ATTENTION:-1}"

PID_FILE="${OUT_DIR}/server.pid"
LOG_FILE="${OUT_DIR}/logs/server.log"
MEMWATCH_LOG="${OUT_DIR}/logs/memwatch.log"
SCOPE_UNIT="${SCOPE_UNIT:-karpo-decision-${PORT}}"

DISK_RESERVE_BYTES="${DISK_RESERVE_BYTES:-10737418240}"   # 10 GiB

# --- memory ------------------------------------------------------------------
#
# There is no KV cache, so the footprint is the weights plus one forward pass of
# MAX_LENGTH tokens, and it stops growing once a pass that size has run.
# server/serve.py runs one before the port opens.
#
#   GPU_CAP_GIB    the most torch may reserve, enforced by torch itself. A
#                  request that needs more gets a 500; nothing else notices.
#   HOST_SIDE_GIB  what the process costs outside torch's allocator: CUDA
#                  context, cuBLAS workspaces, the Python heap. Measured: 7.3
#                  (MemAvailable fell 29.7 GiB with 22.4 reserved by torch).
GPU_CAP_GIB="${GPU_CAP_GIB:-26}"
HOST_SIDE_GIB="${HOST_SIDE_GIB:-8}"
# MemAvailable that must remain with the cap fully used. ALDRISE's own watchdog
# kills it under 5 GiB, and this recipe's fires under 9, so 14 leaves both room.
HOST_FLOOR_GIB="${HOST_FLOOR_GIB:-14}"
# Host-side cap (systemd scope). CUDA allocations are not charged to it on GB10.
CGROUP_MEM_GIB="${CGROUP_MEM_GIB:-10}"

# --- co-tenancy --------------------------------------------------------------
#
# Two watchdogs share one pool, and this one must always fire first, so that a
# squeeze costs this server and not ALDRISE (KILL_FLOOR_GIB=5, 3 samples x 1 s).
# It has a higher floor and half the reaction time.
MEMWATCH_MIN_GIB="${MEMWATCH_MIN_GIB:-9}"
MEMWATCH_MIN_FREE_GIB="${MEMWATCH_MIN_FREE_GIB:-1}"
MEMWATCH_FREE_GATE_GIB="${MEMWATCH_FREE_GATE_GIB:-11}"
MEMWATCH_SAMPLES="${MEMWATCH_SAMPLES:-3}"
MEMWATCH_INTERVAL="${MEMWATCH_INTERVAL:-0.5}"
STOP_TIMEOUT="${STOP_TIMEOUT:-20}"

budget_bytes() { printf '%s' "$(( (GPU_CAP_GIB + HOST_SIDE_GIB) * 1073741824 ))"; }
admission_bytes() { printf '%s' "$(( $(budget_bytes) + HOST_FLOOR_GIB * 1073741824 ))"; }

budget_table() {
  printf '    GPU cap              %s GiB  (weights %s; the rest is one %s-token pass)\n' \
    "${GPU_CAP_GIB}" "$(human_bytes "${MODEL_TOTAL_BYTES}")" "${MAX_LENGTH}"
  printf '    host side            %s GiB\n' "${HOST_SIDE_GIB}"
  printf '    must remain          %s GiB  (HOST_FLOOR_GIB)\n' "${HOST_FLOOR_GIB}"
}

# --- shared helpers ----------------------------------------------------------

mem_available_bytes() { awk '/^MemAvailable:/ {print $2 * 1024; exit}' /proc/meminfo; }
mem_free_bytes()      { awk '/^MemFree:/ {print $2 * 1024; exit}' /proc/meminfo; }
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

resolve_hf_token() {
  if [[ -z "${HF_TOKEN:-}" ]]; then
    local token_file="${HF_TOKEN_PATH:-${HF_HOME}/token}"
    [[ -r "${token_file}" ]] && HF_TOKEN="$(tr -d '[:space:]' <"${token_file}")"
  fi
  export HF_TOKEN="${HF_TOKEN:-}"
}

# Verify the pinned snapshot against the manifest, skipping the re-hash when
# the files' (path, size, mtime) have not moved since the last full pass.
# FORCE_VERIFY=1 always re-hashes.
verify_snapshot() {
  local stamp fingerprint
  stamp="${OUT_DIR}/verified-$(basename "${MANIFEST}" .json)-${MODEL_REVISION:0:12}.stamp"
  fingerprint="$(python3 - "${MANIFEST}" "${SNAPSHOT_DIR}" <<'PYEOF'
import json, os, sys
manifest, root = sys.argv[1], sys.argv[2]
rows = []
for item in json.load(open(manifest))["files"]:
    try:
        st = os.stat(os.path.join(root, item["path"]))
    except OSError:
        print("MISSING"); raise SystemExit(0)
    rows.append(f'{item["path"]}:{st.st_size}:{int(st.st_mtime)}')
print("|".join(rows))
PYEOF
)"
  if [[ "${FORCE_VERIFY:-0}" != "1" && "${fingerprint}" != "MISSING" \
        && -f "${stamp}" && "$(cat "${stamp}")" == "${fingerprint}" ]]; then
    printf 'already verified since last change (FORCE_VERIFY=1 to re-hash)\n'
    return 0
  fi
  [[ "${fingerprint}" != "MISSING" ]] || {
    printf 'snapshot incomplete: %s\n' "${SNAPSHOT_DIR}" >&2
    return 1
  }
  python3 "${EXPERIMENT_DIR}/scripts/download_snapshot.py" \
    --manifest "${MANIFEST}" --hf-home "${HF_HOME}" --verify-only >/dev/null || return 1
  mkdir -p "${OUT_DIR}"
  printf '%s' "${fingerprint}" >"${stamp}"
  printf 'verified %s files against the manifest\n' \
    "$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["files"]))' "${MANIFEST}")"
}

# --- native process helpers --------------------------------------------------
#
# No container, so the pidfile is the only handle, and a stale one is the
# normal case after a crash.

server_pid() {
  [[ -f "${PID_FILE}" ]] || return 1
  local pid
  pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
  [[ "${pid}" =~ ^[0-9]+$ ]] || return 1
  kill -0 "${pid}" 2>/dev/null || return 1
  # A recycled pid would otherwise look like a live server.
  tr '\0' ' ' <"/proc/${pid}/cmdline" 2>/dev/null | grep -q 'server/serve.py' || return 1
  printf '%s' "${pid}"
}

server_running() { server_pid >/dev/null 2>&1; }

probe_host() {
  case "${HOST}" in
    0.0.0.0|::|"") printf '127.0.0.1' ;;
    *)             printf '%s' "${HOST}" ;;
  esac
}
