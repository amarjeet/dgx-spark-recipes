#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 amarjeet
#
# Shared configuration for NemoChonk Nano 95B on spark.cu. Sourced by every
# script here: the only place paths, pins, profiles and helpers are defined.
#
# Native recipe: weights are in HF_HOME, the engine source and build in
# SRC_ROOT, logs and results in OUT_DIR (CONVENTIONS.md).
set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_NAME="NemoChonk-Nano-95B-MXFP4-spark-cu"

# --- storage -----------------------------------------------------------------
HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
SRC_ROOT="${SRC_ROOT:-${HOME}/src}"
OUT_DIR="${OUT_DIR:-${XDG_STATE_HOME:-${HOME}/.local/state}/dgx-spark-recipes/${EXPERIMENT_NAME}}"

# --- engine ------------------------------------------------------------------
FORK_REPO="${FORK_REPO:-https://github.com/andginja/spark.cu.git}"
FORK_TAG="v12.0.2"
FORK_COMMIT="${FORK_COMMIT:-2dbbf638ad2c68ab2ea33b7ff69b75a85d05413d}"
FORK_DIR="${FORK_DIR:-${SRC_ROOT}/spark.cu-${FORK_COMMIT:0:7}}"
CUDA_PATH="${CUDA_PATH:-/usr/local/cuda}"
ENGINE_BIN="${FORK_DIR}/build/spark-cu"

# --- weights -----------------------------------------------------------------
# Each manifest pins one repo, its revision and every file's size and digest.
MANIFESTS=(model dflash eagle3)
manifest() { printf '%s/manifests/%s.json' "${EXPERIMENT_DIR}" "$1"; }
manifest_field() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$(manifest "$1")" "$2"; }
repo_dir() { local r; r="$(manifest_field "$1" repo)"; printf '%s/hub/models--%s' "${HF_HOME}" "${r//\//--}"; }
snapshot_dir() { printf '%s/snapshots/%s' "$(repo_dir "$1")" "$(manifest_field "$1" revision)"; }

# --- profiles ----------------------------------------------------------------
# karpo  low-memory weights and a small KV pool, to leave room for the Karpo
#        Decision recipe at 16K. Start this server first.
# solo   upstream's own capacity settings. Nothing else fits beside it.
#
# NEED_GIB is the MemAvailable a start requires. These are ESTIMATES from
# upstream's documented sizes and one field report (README, "Memory").
PROFILE="${PROFILE:-karpo}"
load_profile() {
  case "${PROFILE}" in
    karpo) BITPLANE_INPLACE="${BITPLANE_INPLACE:-1}"; MAX_SEQ="${MAX_SEQ:-262144}"
           KV_TOKENS="${KV_TOKENS:-524288}"; MAX_BATCH="${MAX_BATCH:-4}"; NEED_GIB="${NEED_GIB:-76}" ;;
    solo)  BITPLANE_INPLACE="${BITPLANE_INPLACE:-0}"; MAX_SEQ="${MAX_SEQ:-1048576}"
           KV_TOKENS="${KV_TOKENS:-2097152}"; MAX_BATCH="${MAX_BATCH:-8}"; NEED_GIB="${NEED_GIB:-104}" ;;
    *) printf 'unknown profile: %s (karpo or solo)\n' "${PROFILE}" >&2; exit 2 ;;
  esac
}

# --- serving -----------------------------------------------------------------
HOST="${HOST:-127.0.0.1}"     # no API key, and CORS is open
PORT="${PORT:-8020}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-nemochonk-nano-95b}"
PRESET="${PRESET:-v12-lossless}"          # or v12-crown: faster, consults fewer experts
NO_VISION="${NO_VISION:-0}"
NO_THINK_GUARD="${NO_THINK_GUARD:-0}"     # 1 removes the thinking budgets AND loop protection
NO_GLOBAL_SAM="${NO_GLOBAL_SAM:-0}"       # 1 stops drafting from other requests' text
# Largest share of the KV pool one saved conversation may hold. A longer one is
# re-read in full every turn. Upstream fixes this at 25 (patches/0002).
SNAPSHOT_POOL_PCT="${SNAPSHOT_POOL_PCT:-50}"
# Largest request body. Clients resend every image as base64 on each turn.
# Upstream fixes this at 32 (patches/0003).
MAX_BODY_MIB="${MAX_BODY_MIB:-128}"

# --- memory guards -----------------------------------------------------------
# Karpo's watchdog fires under 9 GiB, so Karpo goes first and this one second.
KILL_FLOOR_GIB="${KILL_FLOOR_GIB:-5}"
# Host side only: CUDA allocations are not charged to a cgroup on GB10.
CGROUP_MEM_GIB="${CGROUP_MEM_GIB:-24}"
# What Karpo's preflight asks for at MAX_LENGTH=16384 GPU_CAP_GIB=26.
KARPO_NEED_GIB=48
DISK_RESERVE_GIB="${DISK_RESERVE_GIB:-10}"
READY_TIMEOUT="${READY_TIMEOUT:-1800}"
STOP_TIMEOUT="${STOP_TIMEOUT:-30}"

PID_FILE="${OUT_DIR}/server.pid"
LOG_FILE="${OUT_DIR}/logs/server.log"
MEMWATCH_LOG="${OUT_DIR}/logs/memwatch.log"

# Longest conversation the engine can reuse between turns, in tokens.
reuse_limit() {
  local t=$(( KV_TOKENS / 64 * SNAPSHOT_POOL_PCT / 100 * 64 ))
  printf '%s' "$(( t < MAX_SEQ ? t : MAX_SEQ ))"
}

# --- helpers -----------------------------------------------------------------
GIB=1073741824
mem_available_bytes() { awk '/^MemAvailable:/ {printf "%d", $2 * 1024; exit}' /proc/meminfo; }
gib() { awk -v b="$1" 'BEGIN {printf "%.1f GiB", b / 1073741824}'; }

patch_applied() { git -C "${FORK_DIR}" apply --reverse --check "$1" 2>/dev/null; }

resolve_hf_token() {
  local f="${HF_TOKEN_PATH:-${HF_HOME}/token}"
  if [[ -z "${HF_TOKEN:-}" && -r "${f}" ]]; then HF_TOKEN="$(tr -d '[:space:]' <"${f}")"; fi
  export HF_TOKEN="${HF_TOKEN:-}"
}

# Verify one pinned snapshot. The re-hash is skipped while every file's size
# and mtime are unchanged since the last full pass; FORCE_VERIFY=1 re-hashes.
verify_snapshot() {
  local name="$1" stamp fp
  stamp="${OUT_DIR}/verified-${name}-$(manifest_field "${name}" revision | cut -c1-12).stamp"
  fp="$(python3 - "$(manifest "${name}")" "$(snapshot_dir "${name}")" <<'PY'
import json, os, sys
rows = []
for f in json.load(open(sys.argv[1]))["files"]:
    try:
        st = os.stat(os.path.join(sys.argv[2], f["path"]))
    except OSError:
        print("MISSING"); raise SystemExit
    rows.append(f'{f["path"]}:{st.st_size}:{int(st.st_mtime)}')
print("|".join(rows))
PY
)"
  [[ "${fp}" != MISSING ]] || { printf '%s: snapshot incomplete (./download.sh)\n' "${name}" >&2; return 1; }
  if [[ "${FORCE_VERIFY:-0}" != 1 && -f "${stamp}" && "$(<"${stamp}")" == "${fp}" ]]; then return 0; fi
  python3 "${EXPERIMENT_DIR}/scripts/download_snapshot.py" --manifest "$(manifest "${name}")" \
    --hf-home "${HF_HOME}" --verify-only >/dev/null || return 1
  mkdir -p "${OUT_DIR}"; printf '%s' "${fp}" >"${stamp}"
}

server_pid() {
  local pid
  [[ -f "${PID_FILE}" ]] || return 1
  pid="$(<"${PID_FILE}")"
  [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null || return 1
  # A recycled pid would otherwise look like a live server. During launch the
  # process is still systemd-run or launch.sh, which also name spark.cu.
  tr '\0' ' ' <"/proc/${pid}/cmdline" 2>/dev/null | grep -q 'spark.cu' || return 1
  printf '%s' "${pid}"
}
probe_host() { case "${HOST}" in 0.0.0.0|::) printf 127.0.0.1 ;; *) printf '%s' "${HOST}" ;; esac; }
