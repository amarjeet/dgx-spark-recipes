#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 amarjeet
#
# Download the pinned weights into the Hugging Face cache, checksum-verified
# and resumable, then expose them as hard-link views (see profiles.sh):
#   Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark   108.6 GiB, 116 files
#   deepseek-ai/DeepSeek-V4.1-Flash-1214               189.1 GiB, the 2 Engram shards + config + index
#
#   ./download.sh                 both (the Engram part is skipped once packed)
#   ./download.sh --verify        re-hash everything already downloaded
#   ./download.sh --prune-engram  after the first start has packed the Engram
#                                 tables: delete the raw shards (frees 189 GiB)
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/profiles.sh"

MODE=download
case "${1:-}" in
  "") ;;
  --verify) MODE=verify ;;
  --prune-engram) MODE=prune ;;
  -h|--help) sed -n '2,/^set -e/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) die "unknown argument: $1" ;;
esac

packed() { [[ -s "${PACKED_ENGRAM_DIR}/engram-l1-r0of1.bin" && -s "${PACKED_ENGRAM_DIR}/engram-l14-r0of1.bin" ]]; }

if [[ "${MODE}" == prune ]]; then
  packed || die "no packed Engram tables in ${PACKED_ENGRAM_DIR} yet: start the server once first"
  hub="${HF_HOME}/hub/models--${ENGRAM_ID//\//--}"
  info "removing ${hub}, its lock directory and ${ENGRAM_VIEW}"
  rm -rf -- "${hub}" "${HF_HOME}/hub/.locks/models--${ENGRAM_ID//\//--}" "${ENGRAM_VIEW}"
  info "done; a re-pack (new ENGRAM_REVISION) would download them again"
  exit 0
fi

# The token is optional (both repos are public) but lifts the rate limit.
if [[ -z "${HF_TOKEN:-}" && -r "${HF_TOKEN_PATH:-${HF_HOME}/token}" ]]; then
  HF_TOKEN="$(tr -d '[:space:]' <"${HF_TOKEN_PATH:-${HF_HOME}/token}")"
fi
export HF_TOKEN="${HF_TOKEN:-}"
[[ -n "${HF_TOKEN}" ]] || info "note: no HF_TOKEN; anonymous downloads are rate-limited"

fetch() {  # fetch MANIFEST
  local extra=(); [[ "${MODE}" == verify ]] && extra=(--verify-only)
  python3 -I "${EXPERIMENT_DIR}/scripts/download_snapshot.py" --manifest "$1" --hf-home "${HF_HOME}" "${extra[@]}"
}

fetch "${MANIFEST}"
python3 -I "${EXPERIMENT_DIR}/scripts/link_view.py" "${MANIFEST}" "${MODEL_SNAPSHOT}" "${MODEL_VIEW}"

if packed && [[ ! -d "${ENGRAM_SNAPSHOT}" ]]; then
  info "Engram tables already packed in ${PACKED_ENGRAM_DIR}; raw shards not needed"
else
  fetch "${ENGRAM_MANIFEST}"
  python3 -I "${EXPERIMENT_DIR}/scripts/link_view.py" "${ENGRAM_MANIFEST}" "${ENGRAM_SNAPSHOT}" "${ENGRAM_VIEW}"
fi
info "next: ./build.sh (if not built), then ./start.sh"
