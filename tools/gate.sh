#!/bin/bash
# Byte-identity gate: builds the standalone engine and dumps the fp32 margins of the three golden sets.
# Usage: gate.sh <tag>   (run under your GPU lock wrapper). Env: WORK_ROOT, MODEL_DIR (default $HOME/models), OUT (default $WORK_ROOT/results/ext).
# Compare two tags with: python3 tools/bytecmp.py <tagA> <tagB> [OUT dir]
set -euo pipefail
: "${WORK_ROOT:?}"; TAG=${1:?tag}; HERE="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-$HOME/models}"; OUT="${OUT:-$WORK_ROOT/results/ext}"
"$HERE/tools/build_standalone.sh" >"$OUT/gate_$TAG.build.log" 2>&1
for s in g120 g40 long; do
  "$WORK_ROOT/build-standalone/rerank_cli" --model "$MODEL_DIR/qwen3-reranker-0.6b-bf16" --ids "$HERE/goldens/$s/hf_ids.json" \
    --out "$OUT/gate_${TAG}_$s.json" --profile > "$OUT/gate_${TAG}_$s.log" 2>&1
done
