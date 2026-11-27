#!/bin/bash
# Runs the three extension tests from the in-tree build inside the GPU container. Env: WORK_ROOT, MODEL_DIR, OUT,
# QRR_TEST_FULL (default 1: every pair of every set; set it to 0 for the default CTest configuration).
set -uo pipefail
: "${WORK_ROOT:?}"; MODEL_DIR="${MODEL_DIR:-$HOME/models}"; OUT="${OUT:-$WORK_ROOT/results/ext/gufo_tests}"
mkdir -p "$(dirname "$OUT")"
FULLARG=(); [ "${QRR_TEST_FULL:-1}" = 1 ] && FULLARG=(-e QRR_TEST_FULL=1)
B=/work/ext-build/extensions/build/qwen3_reranker/build
podman run --rm --security-opt label=disable --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ulimit memlock=-1:-1 -v gufo-nix:/nix -v "$WORK_ROOT":/work -v "$MODEL_DIR":/models:ro \
  -e MODEL_DIR=/models/qwen3-reranker-0.6b-bf16 -e GOLDEN_DIR=/work/ext/goldens ${FULLARG[@]} -e HOME=/work/home \
  docker.io/nixos/nix:latest sh -c "$B/qwen3_reranker_probe_test; $B/qwen3_reranker_prompt_test; $B/qwen3_reranker_engine_test" 2>&1 | tee "$OUT.log"
