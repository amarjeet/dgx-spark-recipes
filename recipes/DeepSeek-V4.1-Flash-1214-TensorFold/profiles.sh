#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Copyright (c) 2026 amarjeet
#
# Shared configuration for DeepSeek-V4.1-Flash-1214 (EXL3, 1.55 bpw) on one DGX
# Spark with TensorFold, wrapping MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark
# (Apache-2.0) at UPSTREAM_COMMIT. Upstream's scripts, Dockerfile and 102
# engine patches run unmodified from their checkout in SRC_ROOT; this file
# supplies the pinned weights, this repo's storage layout, the profiles and the
# guards, as environment variables upstream's scripts/config.sh reads first.
#
# Sourced by build.sh / download.sh / preflight.sh / start.sh / stop.sh /
# status.sh / bench.sh -- the ONLY place paths, the profile table and helpers
# are defined.
#
# Usage:  source profiles.sh          # paths + defaults only
#         select_profile text         # additionally sets the profile vars

set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_NAME="DeepSeek-V4.1-Flash-1214-TensorFold"

# --- storage -----------------------------------------------------------------

HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
DGX_SPARK_ROOT="${DGX_SPARK_ROOT:-${HOME}/dgx-spark}"
SRC_ROOT="${SRC_ROOT:-${HOME}/src}"
OUT_DIR="${OUT_DIR:-${XDG_STATE_HOME:-${HOME}/.local/state}/dgx-spark-recipes/${EXPERIMENT_NAME}}"
DISK_RESERVE_BYTES="${DISK_RESERVE_BYTES:-10737418240}"   # 10 GiB

# Upstream keeps its generated data in its own default places, which this
# recipe leaves alone (nothing else on this host uses them):
#   ~/.cache/dsv41-tensorfold     packed Engram (189 GiB), fast-load cache
#                                 (~108 GiB), AOT kernels, sessions, logs
#   ~/.local/state/dsv41-tensorfold   prepared marker, memguard pid, build context
DSV41_CACHE_ROOT="${HOME}/.cache/dsv41-tensorfold"

# --- upstream recipe -----------------------------------------------------------

UPSTREAM_REPO="${UPSTREAM_REPO:-https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark.git}"
UPSTREAM_COMMIT="${UPSTREAM_COMMIT:-b08c3201e943558f85cfce5b90d933b53051b542}"   # tag-less "Initial release", 2026-12-17
UPSTREAM_DIR="${UPSTREAM_DIR:-${SRC_ROOT}/DeepSeek-V4.1-Flash-1214-One-DGX-Spark-${UPSTREAM_COMMIT:0:7}}"

# --- weights -------------------------------------------------------------------

# Which of Mia's two 1.55 bpw checkpoints, as upstream's DERISKED flag:
#   1 (default here): quantized from Blackfrost-Research's DERISKED-FP8, a
#     weight-modified DeepSeek-V4.1-Flash-1214 (no fine-tuning data) aimed at
#     cybersecurity work
#   0: quantized from DeepSeek's own release
# Both are served as deepseek-v4.1-flash on the same port, so clients need no
# change; /v1/models does not say which one is loaded (status.sh does).
# Same size, same DSpark and vision parts, same Engram tables. Each gets its own
# weights view and, since upstream keys its caches by that view's name, its own
# ~108 GiB fast-load copy.
DERISKED="${DERISKED:-1}"
case "${DERISKED}" in
  1) MODEL_ID="Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark"
     MODEL_REVISION="${MODEL_REVISION:-2f1d3c7b0bf13c9bdac6915864c37c87e10e6766}"
     MANIFEST="${EXPERIMENT_DIR}/manifests/model-derisked.json"
 ;;
  0) MODEL_ID="Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark"
     MODEL_REVISION="${MODEL_REVISION:-79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0}"
     MANIFEST="${EXPERIMENT_DIR}/manifests/model.json"
 ;;
  *) printf 'error: DERISKED must be 0 or 1 (got: %s)\n' "${DERISKED}" >&2; exit 2 ;;
esac
# The Engram tables (layers 1 and 14) are not in Mia's pack: upstream reads
# them from DeepSeek's own release and packs them for one rank.
ENGRAM_ID="deepseek-ai/DeepSeek-V4.1-Flash-1214"
ENGRAM_REVISION="${ENGRAM_REVISION:-1589ebaad349c28fa53ee02584ff0b48c1728522}"
ENGRAM_MANIFEST="${EXPERIMENT_DIR}/manifests/engram.json"

snapshot_dir() { printf '%s/hub/models--%s/snapshots/%s' "${HF_HOME}" "${1//\//--}" "$2"; }
MODEL_SNAPSHOT="$(snapshot_dir "${MODEL_ID}" "${MODEL_REVISION}")"
ENGRAM_SNAPSHOT="$(snapshot_dir "${ENGRAM_ID}" "${ENGRAM_REVISION}")"

# Upstream bind-mounts MODEL_DIR (and the Engram source) into its containers
# by itself. A hub snapshot is relative symlinks into ../../blobs, which
# dangle inside such a mount, so scripts/link_view.py builds a plain directory
# of HARD links to the blobs instead: the same inodes, zero extra bytes, and
# the hub cache stays the one copy. Deleting the hub entry alone then frees
# nothing; remove the view as well (download.sh --prune-engram does both).
MODEL_VIEW="${MODEL_VIEW:-${DGX_SPARK_ROOT}/base-models/${MODEL_ID#*/}-${MODEL_REVISION:0:8}}"
ENGRAM_VIEW="${ENGRAM_VIEW:-${DGX_SPARK_ROOT}/base-models/DeepSeek-V4.1-Flash-1214-engram-${ENGRAM_REVISION:0:8}}"
# Written by upstream's packer, read at every start. Once it exists the raw
# Engram shards (189 GiB) are no longer needed.
PACKED_ENGRAM_DIR="${DSV41_CACHE_ROOT}/engram-${ENGRAM_REVISION:0:8}-r0of1"

# --- serving -------------------------------------------------------------------

# Loopback by default, unlike upstream (0.0.0.0): there is no API key unless
# API_KEY=1, and the vision path fetches image URLs it is handed.
HOST="${HOST:-127.0.0.1}"
# 8888 is upstream's and the Qwen3.8 vLLM recipe's; 8011-8017 are taken here.
PORT="${PORT:-8018}"
SERVED_NAME="${SERVED_NAME:-deepseek-v4.1-flash}"
CONTAINER_NAME="${CONTAINER_NAME:-deepseek-v4.1-flash-1214-tf}"
VISION_CONTAINER="${VISION_CONTAINER:-deepseek-v4.1-flash-1214-vision}"

# --- memory --------------------------------------------------------------------
#
# 107.6 GiB of weights stay resident on a 121.7 GiB box. Upstream measured
# 3.8 GiB as the lowest MemAvailable at 1M context with spark-attic lending
# 2 GiB of display carveout; without it, that 2 GiB has to come out of the
# main pool, which is why every profile but full halves the context.
# Three guards, all upstream's: start.sh waits for MIN_AVAIL_GIB before it
# launches, the engine refuses a KV pool that would leave less than
# FLOOR_HARD_GIB (PoolDoesNotFit, exit 70), and memguard.sh kills the
# container when MemAvailable stays under MEMGUARD_GIB for MEMGUARD_HOLD_S or
# drops under MEMGUARD_HARD_GIB. preflight.sh adds the host checks.
MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-110}"

DEFAULT_PROFILE="${DEFAULT_PROFILE:-text}"
PROFILES="text vision full"

# select_profile NAME: sets the profile's knobs unless the environment already
# set them, then exports what upstream's config.sh reads.
select_profile() {
  PROFILE="${1:-${DEFAULT_PROFILE}}"
  case "${PROFILE}" in
    text)    : "${VISION:=0}" "${CONTEXT:=524288}"  "${POOL_TOKENS:=524288}"  "${ATTIC:=auto}" ;;
    vision)  : "${VISION:=1}" "${CONTEXT:=524288}"  "${POOL_TOKENS:=524288}"  "${ATTIC:=auto}" ;;
    full)    : "${VISION:=1}" "${CONTEXT:=1048576}" "${POOL_TOKENS:=1048576}" "${ATTIC:=1}" ;;
    *) printf 'error: unknown profile %s (one of: %s)\n' "${PROFILE}" "${PROFILES}" >&2; return 2 ;;
  esac
  export VISION CONTEXT POOL_TOKENS ATTIC
}

# What upstream's scripts/config.sh needs to serve these pinned weights from
# this layout. Called by every script that runs one of upstream's.
upstream_env() {
  export TP=1 DERISKED AUTO_DOWNLOAD=0
  export MODEL_REPO="${MODEL_ID}" MODEL_DIR="${MODEL_VIEW}"
  export ENGRAM_ID ENGRAM_REVISION ENGRAM_SOURCE_DIR="${ENGRAM_VIEW}"
  export HF_CACHE="${HF_HOME}"
  export HOST PORT SERVED_NAME CONTAINER_NAME VISION_CONTAINER MIN_AVAIL_GIB
}

# --- helpers ---------------------------------------------------------------------

info() { printf '%s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }

mem_available_gib() { awk '/^MemAvailable:/ {printf "%.1f", $2 / 1048576}' /proc/meminfo; }

# upstream_eval 'EXPR': evaluates EXPR in a bash that has sourced upstream's
# config.sh with this recipe's environment (e.g. upstream_eval 'echo $IMAGE').
upstream_eval() {
  ( upstream_env; cd "${UPSTREAM_DIR}" && source ./scripts/config.sh >/dev/null && eval "$1" )
}

upstream_checkout_ok() {
  [[ -d "${UPSTREAM_DIR}/.git" ]] || return 1
  [[ "$(git -C "${UPSTREAM_DIR}" rev-parse HEAD 2>/dev/null)" == "${UPSTREAM_COMMIT}" ]] || return 1
  [[ -z "$(git -C "${UPSTREAM_DIR}" status --porcelain --untracked-files=no)" ]]
}
