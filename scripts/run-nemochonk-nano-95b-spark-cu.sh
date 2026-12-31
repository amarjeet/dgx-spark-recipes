#!/usr/bin/env bash
#
# Thin launcher for recipes/NemoChonk-Nano-95B-MXFP4-spark-cu. start.sh runs
# preflight itself; build.sh and download.sh are separate, on purpose.
#
# Usage: run-nemochonk-nano-95b-spark-cu.sh [karpo|solo]
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/recipes/NemoChonk-Nano-95B-MXFP4-spark-cu/start.sh" "$@"
