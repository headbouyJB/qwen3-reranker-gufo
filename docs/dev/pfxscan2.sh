#!/bin/bash
# Shared prefix vs full prefill, per query set of g120 and g40, with the standalone CLI (tools/build_standalone.sh).
# Env: WORK_ROOT (holds build-standalone/ and a scratch dir results/ext/), MODEL_DIR (parent of the model directory).
# Prints "<set> <query> <pairs> differ <n>" per query set; every n must be 0.
set -u
: "${WORK_ROOT:?}"; MODEL_DIR="${MODEL_DIR:-$HOME/models}"
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
BIN="$WORK_ROOT/build-standalone/rerank_cli"; M="$MODEL_DIR/qwen3-reranker-0.6b-bf16"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
for set in g120 g40; do
I="$HERE/goldens/$set/hf_ids.json"
for q in $(python3 -c "
import json
d=json.load(open(\"$I\")); print(\" \".join(sorted({k.rsplit(\"-\",1)[0] for k in d})))"); do
  ONLY=$(python3 -c "
import json
d=json.load(open(\"$I\")); print(\",\".join(k for k in d if k.rsplit(\"-\",1)[0]==\"$q\"))")
  "$BIN" --model "$M" --ids "$I" --only "$ONLY" --out "$T/n.json" >/dev/null 2>&1
  "$BIN" --model "$M" --ids "$I" --only "$ONLY" --shared-prefix auto --out "$T/s.json" >/dev/null 2>&1
  python3 - "$T" <<PY
import json,sys
a=json.load(open(sys.argv[1]+"/n.json")); b=json.load(open(sys.argv[1]+"/s.json"))
d=[k for k in a if a[k]["bits"]!=b[k]["bits"]]
print("$set $q", len(a), "differ", len(d))
PY
done; done
