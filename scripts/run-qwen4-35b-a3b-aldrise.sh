#!/usr/bin/env bash
#
# Thin launcher for recipes/Qwen4-35B-A3B-Aldrise. start.sh runs preflight itself.
#
# Usage: run-qwen4-35b-a3b-aldrise.sh [restart] [native|vision]
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/recipes/Qwen4-35B-A3B-Aldrise/start.sh" "$@"
