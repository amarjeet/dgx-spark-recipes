#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 amarjeet
#
# Is it up, what is it serving, how much memory is left.
set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/profiles.sh"
set +e
printf 'container  %s\n' "$(docker inspect -f '{{.State.Status}} since {{.State.StartedAt}}' "${CONTAINER_NAME}" 2>/dev/null || echo 'not running')"
[[ -r "${OUT_DIR}/state" ]] && sed 's/^/           /' "${OUT_DIR}/state"
host=$(sed -n 's/^host=//p' "${OUT_DIR}/state" 2>/dev/null); [[ -z "${host}" || "${host}" == 0.0.0.0 ]] && host=127.0.0.1
port=$(sed -n 's/^port=//p' "${OUT_DIR}/state" 2>/dev/null); port=${port:-${PORT}}
printf 'api        %s\n' "$(curl -s --max-time 5 "http://${host}:${port}/v1/models" | python3 -c 'import json,sys; print(", ".join(m["id"] for m in json.load(sys.stdin)["data"]))' 2>/dev/null || echo 'no answer')"
printf 'memory     MemAvailable %s GiB\n' "$(mem_available_gib)"
pid=$(cat "${HOME}/.local/state/dsv41-tensorfold/memguard.pid" 2>/dev/null)
[[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null && printf 'memguard   running (pid %s)\n' "${pid}" || printf 'memguard   not running\n'
[[ -r /run/spark-attic/status.json ]] && printf 'attic      %s\n' "$(head -c 300 /run/spark-attic/status.json)"
exit 0
