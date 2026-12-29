#!/usr/bin/env bash
#
# Thin launcher for recipes/Karpo-Decision-31B-NVFP4-torch.
#
# start.sh runs preflight itself: this recipe is meant to start beside a running
# server (Qwen4 ALDRISE), and that check is what keeps the co-tenant clear. It
# does not run setup.sh or download.sh: a several-GB venv and a 19 GiB download
# should be started on purpose.
#
# Usage: run-karpo-decision-31b-nvfp4.sh      (HOST, PORT, MAX_LENGTH, GPU_CAP_GIB)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../recipes/Karpo-Decision-31B-NVFP4-torch"
exec ./start.sh
