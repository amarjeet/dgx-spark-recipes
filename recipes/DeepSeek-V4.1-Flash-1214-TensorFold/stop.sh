#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 amarjeet
#
# Stop the server through upstream's stop.sh: saves the container log to
# ~/.cache/dsv41-tensorfold/logs, removes the containers, stops the memory
# guard. DRY_RUN=1 says what it would stop.
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/profiles.sh"
upstream_env
( cd "${UPSTREAM_DIR}" && ./stop.sh "$@" )
[[ "${DRY_RUN:-0}" == 1 ]] || rm -f "${OUT_DIR}/state"
