#!/bin/bash
# Resume an interrupted Qwen3-Reranker-4B SciFact run: score.py skips pairs already present in the output file.
# (In the published run a time limit stopped it after 1,176 of 2,000 pairs; this finished the other 824.)
# usage: MODEL_ROOT=<model dirs> PY=<python> resume4b.sh INPUT_DIR OUT_DIR [THREADS]
set -e
IN=$1; OUT=$2; TH=${3:-30}; PY=${PY:-python3}; HERE=$(cd "$(dirname "$0")" && pwd)
"$PY" "$HERE/score.py" qwen4b "$IN/pairs_scifact_sub100.json" "$OUT/scifact_sub100_qwen4b.jsonl" $TH
