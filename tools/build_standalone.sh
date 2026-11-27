#!/bin/bash
# Builds the engine and rerank_cli with the host ROCm (no Gufo needed). Env: WORK_ROOT, ROCM_PATH.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
# TheRock layout nests the toolchain under opt/rocm/core-7.14.
[ -d "$ROCM_PATH/opt/rocm/core-7.14" ] && ROCM_PATH="$ROCM_PATH/opt/rocm/core-7.14"
export ROCM_PATH HIP_PATH="$ROCM_PATH" PATH="$ROCM_PATH/bin:$PATH"
OUT="${WORK_ROOT:?set WORK_ROOT}/build-standalone"
mkdir -p "$OUT"
hipcc -O3 -std=c++20 --offload-arch=gfx1151 -I "$HERE/src" \
  "$HERE/src/engine.cpp" "$HERE/src/config.cpp" "$HERE/src/hip/kernels.hip" "$HERE/tools/rerank_cli.cpp" \
  -o "$OUT/rerank_cli" "$@"
echo "built $OUT/rerank_cli"
# The GPU test also builds without Gufo (it only needs the engine).
hipcc -O3 -std=c++20 --offload-arch=gfx1151 -I "$HERE/src" \
  "$HERE/src/engine.cpp" "$HERE/src/config.cpp" "$HERE/src/hip/kernels.hip" "$HERE/tests/engine_test.cpp" \
  -o "$OUT/engine_test" "$@"
echo "built $OUT/engine_test"
