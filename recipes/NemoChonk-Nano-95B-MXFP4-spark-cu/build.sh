#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 amarjeet
#
# Build spark.cu from the pinned commit in SRC_ROOT. No root, no weights.
#
# Upstream's parallel build can peak near 44 GB (three compiles of up to
# 14.6 GB). This one runs a single compile at a time, at low priority, in a
# scope capped at BUILD_MEM_GIB, so it is safe beside a running model server.
#
# Usage: ./build.sh        JOBS=1 SPLIT_JOBS=4 BUILD_MEM_GIB=20
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"
JOBS="${JOBS:-1}" SPLIT_JOBS="${SPLIT_JOBS:-4}" BUILD_MEM_GIB="${BUILD_MEM_GIB:-20}"

[[ "$(uname -m)" == aarch64 ]] || { printf 'error: GB10 (aarch64) only\n' >&2; exit 1; }
[[ -x "${CUDA_PATH}/bin/nvcc" ]] || { printf 'error: no nvcc under %s\n' "${CUDA_PATH}" >&2; exit 1; }
avail="$(mem_available_bytes)"
(( avail >= (BUILD_MEM_GIB + 8) * GIB )) || {
  printf 'error: %s available; the build may use %s GiB and should leave 8\n' "$(gib "${avail}")" "${BUILD_MEM_GIB}" >&2; exit 1; }

[[ -d "${FORK_DIR}/.git" ]] || git clone "${FORK_REPO}" "${FORK_DIR}"
if [[ "$(git -C "${FORK_DIR}" rev-parse HEAD)" != "${FORK_COMMIT}" ]]; then
  git -C "${FORK_DIR}" fetch origin
  git -C "${FORK_DIR}" checkout --detach "${FORK_COMMIT}"
fi
# Fixes this recipe carries on top of the pin; preflight.sh checks they are in.
for p in "${EXPERIMENT_DIR}"/patches/*.patch; do
  patch_applied "${p}" || git -C "${FORK_DIR}" apply "${p}"
done
systemd-run --user --scope --quiet --collect -p "MemoryMax=${BUILD_MEM_GIB}G" -p MemorySwapMax=0 \
  nice -n 15 make -C "${FORK_DIR}" -j"${JOBS}" engine \
    ARCH=sm_121a EXACT=0 NVCC="${CUDA_PATH}/bin/nvcc" NVCC_SPLIT_JOBS="${SPLIT_JOBS}"

# Captured first: grep -q would close the pipe early and pipefail would call that a failure.
elfs="$("${CUDA_PATH}/bin/cuobjdump" --list-elf "${ENGINE_BIN}")"
[[ "${elfs}" == *sm_121a* ]] || { printf 'error: no sm_121a code in %s\n' "${ENGINE_BIN}" >&2; exit 1; }
printf 'OK: %s @ %s (%s)\n' "${ENGINE_BIN}" "${FORK_COMMIT:0:12}" "${FORK_TAG}"
