#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Build the ALDRISE engine, its C++ HTTP server and drafter library from the
# pinned commit, in SRC_ROOT. Both profiles run these binaries. No root, no weights.
#
# Usage: ./build.sh            JOBS=4
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"

[[ "$(uname -m)" == aarch64 ]] || { printf 'error: GB10 (aarch64) only\n' >&2; exit 1; }
[[ -x "${CUDA_PATH}/bin/nvcc" ]] || { printf 'error: no nvcc under %s\n' "${CUDA_PATH}" >&2; exit 1; }
[[ -d "${FORK_DIR}/.git" ]] || git clone "${FORK_REPO}" "${FORK_DIR}"
if [[ "$(git -C "${FORK_DIR}" rev-parse HEAD)" != "${FORK_COMMIT}" ]]; then
  git -C "${FORK_DIR}" fetch origin
  git -C "${FORK_DIR}" checkout --detach "${FORK_COMMIT}"
fi
make -C "${FORK_DIR}" -j"${JOBS:-4}" CUDA_HOME="${CUDA_PATH}" BUILD_DIR="${BIN_DIR}"
# Captured first: grep -q would close the pipe early and pipefail would call that a failure.
elfs="$("${CUDA_PATH}/bin/cuobjdump" --list-elf "${BIN_DIR}/q4_engine")"
[[ "${elfs}" == *sm_121a* ]] || {
  printf 'error: q4_engine has no sm_121a code; it would not run on this GPU\n' >&2; exit 1; }
printf 'OK: %s @ %s\n' "${BIN_DIR}" "${FORK_COMMIT:0:12}"
