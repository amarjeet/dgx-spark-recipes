#!/usr/bin/env bash
#
# Thin launcher for recipes/Qwen4-35B-A3B-NVFP4-vLLM.
#
# Runs preflight before start: the server takes ~80 GiB of unified memory and
# will not run beside another large model, and failing in preflight beats
# failing during a load. It sets no storage paths -- the recipe's own defaults
# already point at each tool's standard location (CONVENTIONS.md).
#
# Usage: run-qwen4-35b-a3b-nvfp4.sh [standard|max]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RECIPE_DIR="${REPO_ROOT}/recipes/Qwen4-35B-A3B-NVFP4-vLLM"
PROFILE="${1:-standard}"

[[ -d "${RECIPE_DIR}" ]] || { printf 'error: recipe not found: %s\n' "${RECIPE_DIR}" >&2; exit 1; }

printf '==> Qwen4-35B-A3B (NVFP4, text + image, MTP) via vLLM\n==> profile: %s\n\n' "${PROFILE}"
cd "${RECIPE_DIR}"
bash ./preflight.sh "${PROFILE}"
printf '\n'
exec bash ./start.sh "${PROFILE}"
