#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Fetch and verify the pinned checkpoint (43.7 GiB, shared with the vLLM recipe
# through the HF cache) and the ALDRISE sidecars (34.3 GiB for one variant).
# Resumable; files already present and correct are not fetched again.
#
# Usage: ./download.sh                  MOE_VARIANT=osaq295
#        ./download.sh --verify-only
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/profiles.sh"
select_profile "${DEFAULT_PROFILE}"
resolve_hf_token
[[ -n "${HF_TOKEN}" ]] || printf 'note: no HF_TOKEN; anonymous downloads can be very slow\n' >&2
if [[ "${1:-}" == --verify-only ]]; then
  python3 "${EXPERIMENT_DIR}/scripts/download_snapshot.py" --manifest "${MODEL_MANIFEST}" --hf-home "${HF_HOME}" --verify-only
  FORCE_VERIFY=1 verify_sidecars; exit
fi
python3 "${EXPERIMENT_DIR}/scripts/download_snapshot.py" --manifest "${MODEL_MANIFEST}" --hf-home "${HF_HOME}"
python3 "${EXPERIMENT_DIR}/scripts/download_sidecars.py" --manifest "${SIDECAR_MANIFEST}" --dest "${QUANT_CAL}" --variants "${MOE_VARIANT}"
verify_sidecars
printf 'next: ./build.sh (once), then ./start.sh [native|vision]\n'
