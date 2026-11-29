# Building and testing

Requirements: a Gufo build that contains both of these upstream changes (gufo-org/gufo): #1443, the `rerank`
capability (`gufo serve rerank`, `rerank.hpp`), and #1442, which lets Gufo's tokenizer load the Qwen3
`tokenizer.json` pre-tokenizer split as shipped. Both are in upstream `main` (from `a07856bb`; built and gated at
`f79f98a0`), so a plain checkout of `main` is enough. Without #1442 the model's tokenizer file is rejected; without #1443
there is no `rerank` capability to register with. Verified on gfx1151 (Strix Halo) with ROCm 7.14 (standalone tools)
and Gufo's nix devshell (in-tree build).

| Variable | Meaning |
| --- | --- |
| `WORK_ROOT` | scratch directory for build outputs |
| `GUFO_SRC` | Gufo checkout of `main` (default `$WORK_ROOT/gufo-src`) |
| `EXT_SRC` | this repository (default: its own root) |
| `MODEL_DIR` | directory containing the model directories (mounted read-only at `/models` in the container) |
| `GOLDEN_DIR` | `goldens/` of this repository |
| `ROCM_PATH` | ROCm install for the standalone build (default `/opt/rocm`) |
| `GPU_RUN` | optional wrapper `GPU_RUN <label> <cmd...>` that serialises GPU and heavy CPU jobs |

## 1. Standalone engine and CLI (no Gufo needed)

```sh
WORK_ROOT=$HOME/work tools/build_standalone.sh
$WORK_ROOT/build-standalone/rerank_cli --model $MODEL_DIR/qwen3-reranker-0.6b-bf16 \
    --ids goldens/g120/hf_ids.json --out margins.json --profile
python3 tools/compare_ref.py margins.json goldens/g120/ref_fp32.json goldens/g120/pairs.json
```

`rerank_cli` takes token ids, so it needs no tokenizer. Options: `--only id,id`, `--batch N` (tokens per forward),
`--no-trim`, `--order reverse|shuffle:SEED`, `--replicate N` (repeat the list, for timing), `--repeat N`,
`--shared-prefix N|auto`, `--profile`.

### Byte-identity gate

Every speed change is gated on identical margin bits for the three golden sets:

```sh
WORK_ROOT=$HOME/work tools/gate.sh old      # on the previous build; writes $WORK_ROOT/results/ext/gate_old_{g120,g40,long}.json
WORK_ROOT=$HOME/work tools/gate.sh new      # after the change
python3 tools/bytecmp.py old new $WORK_ROOT/results/ext
```

The current baseline is `docs/dev/margins_*.json`.

### Benchmark tables

`tools/collect_serve.py` records a served run (payload output and server log) into `docs/dev/serve_results.json`;
`python3 tools/make_benchmarks.py` regenerates `docs/BENCHMARKS.md`.

## 2. In-tree build (Gufo with the extension), tests, serving

```sh
WORK_ROOT=$HOME/work GUFO_SRC=$HOME/gufo EXT_SRC=$PWD MODEL_DIR=$HOME/models tools/build_gufo.sh
```

This configures `cmake --preset gpu-test -DGUFO_EXTENSION_DIRS=<this repository>` inside Gufo's nix devshell and
builds `gufo` and the three test binaries into `$WORK_ROOT/ext-build`.

Tests (CPU: probe, prompt; GPU: engine). The GPU test needs the device in the container
(`--device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1`):

```sh
MODEL_DIR=/models/qwen3-reranker-0.6b-bf16 GOLDEN_DIR=/work/ext/goldens  ext-build/.../qwen3_reranker_probe_test
... qwen3_reranker_prompt_test        # template + tokenizer goldens against HF ids
... qwen3_reranker_engine_test        # accuracy vs fp32 + exactness guarantees (QRR_TEST_FULL=1: all 120 pairs)
```

Serving:

```sh
gufo serve rerank --model $MODEL_DIR/qwen3-reranker-0.6b-bf16 -p 8099
RR_DOCS_DIR=<dir of markdown files> RR_PORT=8099 python3 tools/rerank_payload.py   # the 40 x ~1,070-token request
# or all of it in one go: tools/serve_bench.sh (starts and stops the server in a container)
```

Developer environment variables (not for production): `QWEN3_RERANKER_BATCH_TOKENS`, `QWEN3_RERANKER_NO_TRIM`,
`QWEN3_RERANKER_NO_PREFIX=1` (do not share the query prefix), `QWEN3_RERANKER_NO_CANON=1` (pre-canonical tiling; experiments only), `QWEN3_RERANKER_PROFILE`, `QWEN3_RERANKER_MARGIN_DUMP=<file>`,
`QWEN3_RERANKER_TRUNCATE=1` (truncate over-length pairs unless the request says otherwise; the default follows the request's `truncate`, false meaning refuse).

## 3. Regenerating the goldens

`tools/make_goldens.py` (needs `transformers`, the official model directory and the golden set + fp32 reference run;
see its docstring).
