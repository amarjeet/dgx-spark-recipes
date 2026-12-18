#!/usr/bin/env bash
# Launcher for recipes/DeepSeek-V4.1-Flash-1214-TensorFold: ./start.sh [restart] [text|vision|full].
# Builds and downloads stay explicit (./build.sh, ./download.sh in the recipe).
exec "$(dirname "$(readlink -f "$0")")/../recipes/DeepSeek-V4.1-Flash-1214-TensorFold/start.sh" "$@"
