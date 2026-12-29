#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 amarjeet
#
# Create the serving environment from pyproject.toml + uv.lock, then prove it
# can actually drive this GPU.
#
#   ./setup.sh            uv sync --locked into $VENV (default ~/venvs/karpo-decision)
#
# The venv lives outside the recipe (CONVENTIONS.md, VENV); uv is pointed at it
# with UV_PROJECT_ENVIRONMENT. uv's package cache stays at its own default,
# ~/.cache/uv, shared with every other uv project on the host. --locked means
# a pyproject.toml edited without re-locking fails here instead of silently
# resolving something new.
set -euo pipefail

case "${1:-}" in
  -h|--help) sed -n '4,14p' "$0" | sed 's/^# \?//'; exit 0 ;;
esac

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"
require_aarch64

command -v uv >/dev/null || { printf 'error: uv is not on PATH (https://docs.astral.sh/uv/)\n' >&2; exit 1; }

printf 'project : %s\n' "${EXPERIMENT_DIR}/pyproject.toml"
printf 'venv    : %s\n\n' "${VENV}"
UV_PROJECT_ENVIRONMENT="${VENV}" uv sync --locked --project "${EXPERIMENT_DIR}"

printf '\nchecking the environment against this GPU\n'
"${PYTHON}" - <<'PYEOF'
import sys
import torch, transformers, triton
from karpo_decision.serve import nvfp4

print(f"  python        {sys.version.split()[0]}")
print(f"  torch         {torch.__version__} (CUDA {torch.version.cuda}), triton {triton.__version__}")
print(f"  transformers  {transformers.__version__}")
if not torch.cuda.is_available():
    raise SystemExit("error: torch cannot see a CUDA device -- a CPU-only wheel was installed?")
cap = torch.cuda.get_device_capability()
print(f"  device        {torch.cuda.get_device_name()} sm_{cap[0]}{cap[1]}; wheel carries {' '.join(torch.cuda.get_arch_list())}")
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
assert torch.isfinite(x @ x).all()
print("  kernel        bf16 matmul ran on the GPU")
# Without the FP4 GEMM the server still starts, but emulated and about 17x slower.
if not nvfp4.native(torch.device("cuda")):
    raise SystemExit("error: the FP4 GEMM is not available; NVFP4 would run emulated")
print("  fp4           native FP4 GEMM available")
PYEOF
printf '\nok. next: ./download.sh, then ./preflight.sh\n'
