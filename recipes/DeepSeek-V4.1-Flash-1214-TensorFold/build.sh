#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 amarjeet
#
# Check out MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark at the pinned
# commit into SRC_ROOT, then build its engine image: upstream TensorFold at
# upstream's pinned commit with upstream's 102 patches, Zig 0.17.0, sm_121, on
# NVIDIA's PyTorch container. The tag carries a hash of everything that goes
# into the image, so upstream's prepare step recognises it and skips the build.
#
#   ./build.sh            check out + build (skips a build whose hash matches)
#   ./build.sh --rebuild  build again from scratch
#   ./build.sh --prepare [PROFILE]
#                         also run upstream's one-time preparation for PROFILE
#                         (packs the Engram tables, generates RoPE tables and
#                         AOT kernels for its context). Needs ./download.sh.
#                         start.sh does this by itself when it is missing.
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/profiles.sh"

REBUILD=0 PREPARE=0 PROF=""
while (($#)); do
  case "$1" in
    --rebuild) REBUILD=1 ;;
    --prepare) PREPARE=1; [[ "${2:-}" =~ ^[a-z]+$ ]] && { PROF=$2; shift; } ;;
    -h|--help) sed -n '2,/^set -e/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
  shift
done

mkdir -p "${SRC_ROOT}" "${OUT_DIR}"
if [[ ! -d "${UPSTREAM_DIR}/.git" ]]; then
  info "cloning ${UPSTREAM_REPO} into ${UPSTREAM_DIR}"
  git clone -q "${UPSTREAM_REPO}" "${UPSTREAM_DIR}"
fi
git -C "${UPSTREAM_DIR}" checkout -q --detach "${UPSTREAM_COMMIT}" 2>/dev/null \
  || { git -C "${UPSTREAM_DIR}" fetch -q origin && git -C "${UPSTREAM_DIR}" checkout -q --detach "${UPSTREAM_COMMIT}"; }
upstream_checkout_ok || die "${UPSTREAM_DIR} is not a clean checkout of ${UPSTREAM_COMMIT:0:12}"
info "upstream  ${UPSTREAM_DIR} @ ${UPSTREAM_COMMIT:0:12}"

# The same docker build upstream's scripts/prepare-tp1.sh runs (its step 2),
# with the values its config.sh computes, so the result is the image it
# expects.
upstream_env
(
  cd "${UPSTREAM_DIR}"
  source ./scripts/config.sh
  hash=$(image_hash)
  built=$(docker image inspect -f '{{index .Config.Labels "tf.hash"}}' "$IMAGE" 2>/dev/null || true)
  if (( REBUILD == 0 )) && [[ "$built" == "$hash" ]]; then
    info "image     $IMAGE already built"
    exit 0
  fi
  docker image inspect "$BASE_IMAGE" >/dev/null 2>&1 || { info "pulling $BASE_IMAGE"; docker pull "$BASE_IMAGE" >/dev/null; }
  info "building  $IMAGE  (TensorFold ${TF_REF:0:12}, $(ls zig/patches-upstream/*.patch | wc -l) patches; ~30-60 min)"
  mkdir -p "$STATE_DIR"
  ctx=$(mktemp -d "$STATE_DIR/build.XXXXXX")
  trap 'rm -rf -- "$ctx"' EXIT
  cp zig/Dockerfile "$ctx/Dockerfile"
  cp -r zig/patches-upstream "$ctx/patches-upstream"
  nocache=(); (( REBUILD )) && nocache=(--no-cache)
  docker build "${nocache[@]}" -t "$IMAGE" -f "$ctx/Dockerfile" \
    --build-arg BASE_IMAGE="$BASE_IMAGE" --build-arg TF_REPO="$TF_REPO" --build-arg TF_REF="$TF_REF" \
    --build-arg ZIG_VERSION="$ZIG_VERSION" --build-arg ZIG_SHA256="$ZIG_SHA256" --build-arg ZIG_MIRRORS="$ZIG_MIRRORS" \
    --build-arg IMAGE_HASH="$hash" "$ctx"
)

# Verify the artifact rather than the build's exit code: every binary upstream
# runs is in it, and the engine was compiled for this GPU.
IMAGE=$(upstream_eval 'echo $IMAGE')
docker run --rm --entrypoint sh "${IMAGE}" -c '
  for b in tensorfold-dsv41 tf-dsv41 tf-dsv41-token-map tf-dsv41-assets tf-dsv41-engram-pack; do
    command -v "$b" >/dev/null || { echo "missing $b"; exit 1; }
  done
  test -s /opt/tensorfold/lib/libtfgrammar.so || { echo "missing libtfgrammar.so"; exit 1; }
  cuobjdump --list-elf /opt/tensorfold/share/tp_mailbox.fatbin 2>/dev/null | grep -q sm_121 || { echo "tp_mailbox.fatbin has no sm_121 code"; exit 1; }
' || die "${IMAGE} is incomplete"
info "verified  ${IMAGE}: engine binaries, grammar library, sm_121 code"

if (( PREPARE )); then
  select_profile "${PROF}"
  upstream_env
  info "preparing profile ${PROFILE} (context ${CONTEXT})"
  "${EXPERIMENT_DIR}/preflight.sh" --weights-only "${PROFILE}"
  ( cd "${UPSTREAM_DIR}" && ./scripts/prepare-tp1.sh )
fi
