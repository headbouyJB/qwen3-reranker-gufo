#!/bin/bash
# Builds Gufo with this extension compiled in (GPU build: HIP, tests on), inside Gufo's nix devshell.
# Env: WORK_ROOT (scratch; the build goes to $WORK_ROOT/ext-build), GUFO_SRC (Gufo checkout with the
# rerank capability; default $WORK_ROOT/gufo-src), EXT_SRC (this repository; default: the parent of tools/),
# MODEL_DIR (mounted read-only at /models). Extra args are extra cmake build targets.
set -euo pipefail
: "${WORK_ROOT:?set WORK_ROOT}"
GUFO_SRC="${GUFO_SRC:-$WORK_ROOT/gufo-src}"
EXT_SRC="${EXT_SRC:-$(cd "$(dirname "$0")/.." && pwd)}"
MODEL_DIR="${MODEL_DIR:-$HOME/models}"
mkdir -p "$WORK_ROOT/ext-build"
TARGETS="gufo qwen3_reranker_probe_test qwen3_reranker_prompt_test qwen3_reranker_engine_test $*"
exec nice -n 10 podman run --rm --security-opt label=disable \
  -e NIX_CONFIG=$'experimental-features = nix-command flakes\nsandbox = false' \
  -v gufo-nix:/nix -v "$GUFO_SRC":/work/gufo-src -v "$EXT_SRC":/work/ext:ro -v "$WORK_ROOT/ext-build":/work/build \
  -v "$MODEL_DIR":/models:ro -w /work/gufo-src docker.io/nixos/nix:latest \
  sh -c "mkdir -p /build && chmod 1777 /build; git config --global --add safe.directory \"*\"; nix develop --accept-flake-config -c sh -c \"cmake --preset gpu-test -B /work/build -DGUFO_EXTENSION_DIRS=/work/ext -DGUFO_BUILD_TOOLS=OFF && cmake --build /work/build --parallel 16 --target $TARGETS\""
