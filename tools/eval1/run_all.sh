#!/bin/bash
# Score all five models on g40, g120 and the SciFact subset, one job at a time (CPU, fp32).
# usage: MODEL_ROOT=<model dirs> PY=<python with torch+transformers> run_all.sh INPUT_DIR OUT_DIR [THREADS]
# INPUT_DIR holds pairs_g40.json, pairs_g120.json, pairs_scifact_sub100.json (from prep.py). score.py is resumable.
set -e
IN=$1; OUT=$2; TH=${3:-30}; PY=${PY:-python3}; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
for set in g40 g120 scifact_sub100; do
  for m in qwen06 gte bge mxbai qwen4b; do
    "$PY" "$HERE/score.py" $m "$IN/pairs_$set.json" "$OUT/${set}_$m.jsonl" $TH
  done
done
