#!/bin/bash
# Serves the extension with `gufo serve rerank` in the GPU container, runs the 40-document payload, stops it.
# Env: WORK_ROOT (build in $WORK_ROOT/ext-build), MODEL_DIR (parent of the model directory), RR_DOCS_DIR (markdown docs
# the payload cuts into 40 documents), OUT (result prefix, default $WORK_ROOT/results/ext/serve), PORT (default 8099).
# Run it under your GPU lock wrapper. Extra args go to `gufo serve rerank`; QWEN3_RERANKER_* variables of the caller pass through.
set -uo pipefail
: "${WORK_ROOT:?}" "${RR_DOCS_DIR:?}"
MODEL_DIR="${MODEL_DIR:-$HOME/models}"; PORT="${PORT:-8099}"; OUT="${OUT:-$WORK_ROOT/results/ext/serve}"
mkdir -p "$(dirname "$OUT")"
ENVARGS=(); for v in $(compgen -e | grep '^QWEN3_RERANKER_'); do ENVARGS+=(-e "$v=${!v}"); done
NAME=rr-serve
podman rm -f $NAME >/dev/null 2>&1
trap 'podman logs $NAME > "$OUT.server.log" 2>&1; podman rm -f $NAME >/dev/null 2>&1' EXIT
podman run -d --name $NAME --security-opt label=disable --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ulimit memlock=-1:-1 --network host -v gufo-nix:/nix -v "$WORK_ROOT":/work -v "$MODEL_DIR":/models:ro \
  -e HOME=/work/home "${ENVARGS[@]}" docker.io/nixos/nix:latest \
  /work/ext-build/gufo serve rerank --model /models/qwen3-reranker-0.6b-bf16 -i 127.0.0.1 -p "$PORT" "$@" >/dev/null
for i in $(seq 1 180); do curl -sf -m 2 http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; sleep 1; done
echo "server up after ~${i}s" | tee "$OUT.payload.txt"
RR_PORT=$PORT python3 -I "$(dirname "$0")/rerank_payload.py" 2>&1 | tee -a "$OUT.payload.txt"
