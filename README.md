# qwen3-reranker-gufo

> **This extension is retired.** Qwen3-Reranker-0.6B is built into Gufo itself: it was merged into `main` in [gufo-org/gufo#1548](https://github.com/gufo-org/gufo/pull/1548). Use Gufo `main` (from `3154fdf6`) or the first release after v0.38.1 instead. The in-tree model includes fixes this extension does not have: request text is never parsed as control tokens (a document here can contain `<|im_end|>` and end its own turn), and each forward is bounded by attention key slots as well as tokens (here a long query with many short documents can take over 12 GiB of extra GPU memory and keep it until the server stops). The registry submission ([gufo-org/gufo-extension#42](https://github.com/gufo-org/gufo-extension/pull/42)) was closed in favour of the core port. This repository is archived; release 0.1.0 stays here for reference only.

A [Gufo](https://github.com/gufo-org/gufo) extension that serves **Qwen3-Reranker-0.6B** (official BF16 safetensors)
through Gufo's `rerank` capability: `gufo serve rerank` with `/v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking` and `/v2/rerank`.

Status: **0.1.0**, first release. Maintainer: headbouyJB.

Supported Gufo revisions: any Gufo whose extension API is 0.3.57 or newer, which is upstream Gufo `main` from `a07856bb` on (built and gated at `f79f98a0`); Gufo v0.37.0 and older are not supported. Requirements:

- a Gufo build that contains **gufo-org/gufo #1443** (the `rerank` capability and `gufo serve rerank`; discussion
  #1434) and **gufo-org/gufo #1442** (accept the Qwen3 pre-tokenizer split, so the model's `tokenizer.json` loads as
  shipped). Both are in `main`; neither is in a Gufo release yet (v0.37.0 has neither);
- an AMD Strix Halo GPU (gfx1151) with ROCm 7.14; the kernels use gfx11 WMMA and wave32;
- the official `Qwen/Qwen3-Reranker-0.6B` safetensors (revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`).

## What it does

- Scores each (query, document) pair exactly as the model card's transformers snippet does: the canonical chat prompt,
  a document cut from the right at 8,192 tokens in total, and `P(yes) = sigmoid(l_yes - l_no)` with the margin kept in
  fp32 ([docs/FORWARD.md](docs/FORWARD.md)).
- Runs the whole request as packed GPU forwards: no padding, exact BF16 weights (no quantisation), bf16 GEMM inputs with
  fp32 accumulation, fp32 residual/norms/RoPE/softmax/head, f16 K/V and attention probabilities. The two-row head and the
  last-layer trim are exact savings, and so is computing the shared query prefix once (on by default; exact by construction
  through canonical tiling, see docs/FORWARD.md).
- Every result is **independent of the batch**: a pair scores the same bits alone, packed with others, reordered, split
  across micro-batches or requests, with the shared prefix computed once or not, with the last layer trimmed or not ([docs/QUALITY.md](docs/QUALITY.md); each
  guarantee has a test).
- Reads text only. The `rerank` API passes queries and documents as parts (text, image, video, audio); an image, video or audio part
  is refused with a 400 `unsupported_input` that names the input.

## Build and use

As a module, on a Gufo source build or package with extension API 0.3.57 or newer (see Gufo's `docs/extensions.md` for what a module build needs):

```sh
gufo extension install qwen3_reranker   # once the Gufo extension registry lists it
gufo extension install https://github.com/headbouyJB/qwen3-reranker-gufo@<commit> --yes
gufo extension list                     # qwen3_reranker 0.1.0 [installed, ready]
```

Or compiled into Gufo:

```sh
# in-tree build (upstream Gufo main, extension compiled in) and tests: see BUILD.md
WORK_ROOT=$HOME/work GUFO_SRC=$HOME/gufo EXT_SRC=$PWD MODEL_DIR=$HOME/models tools/build_gufo.sh
gufo serve rerank --model $MODEL_DIR/qwen3-reranker-0.6b-bf16 -p 8099
curl -s localhost:8099/v1/rerank -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-reranker-0.6b","query":"what is a reranker","documents":["...","..."],"top_n":2}'
```

Full instructions, environment variables and the standalone CLI: [BUILD.md](BUILD.md).

## Quality (against fp32 transformers on the official weights)

Reference: fp32 margin from the same BF16 weights run as fp32, one pair per forward. Tolerances and rank rules:
[goldens/TOLERANCES.md](goldens/TOLERANCES.md). Measured by `qwen3_reranker_engine_test` with `QRR_TEST_FULL=1`
(log: `docs/dev/engine_tests.txt`):

| Golden set | Pairs | mean / p99 / max abs error of the margin | Rank rules |
|---|---|---|---|
| 120 pairs, 12 queries | 120 | 0.0167 / 0.064 / 0.0675 | top-1 12/12, no order flip of fp32 gaps above 0.15 |
| 8 queries x 40 documents | 320 | 0.0184 / 0.057 / 0.0999 | top-1 8/8, top-5/10 sets exact, Kendall tau mean 0.995 (min 0.990) |
| long (1,072 to 8,192 tokens) | 7 | 0.0111 / 0.0261 / 0.0261 | no drift growth with length |

For scale, llama.cpp with Q8_0 weights on the 320-pair set: mean 0.129, p99 0.59, max 0.74, Kendall tau mean 0.968
(goldens/TOLERANCES.md section 1). This engine's mean error is about 7x lower (0.0184 against 0.129 on the same set). Token counts equal the Hugging
Face reference on every pair (including the NFD pair, 705 tokens; llama.cpp gives 717).

How the model compares with four other open rerankers on our golden sets and BEIR SciFact (reference fp32 scores, with confidence intervals and FLOP cost): [docs/QUALITY-COMPARISON.md](docs/QUALITY-COMPARISON.md).

## Speed

One request of 40 documents, 42,765 prompt tokens (about 1,070 per pair), through `gufo serve rerank` over HTTP, Strix
Halo APU, ROCm 7.14. Commands, per-stage profiles and per-path percentages of the ceiling:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) (generated from `docs/dev/serve_results.json`). Build labels such as `d6b01d4` name
pre-publication development builds; they are not in this repository's history.

| Build | Request time | Tokens/s |
|---|---|---|
| first working served build (`e68ec8f`) | 3.09 s | 13.8k |
| batch-invariant GEMM with padded pitch, fused epilogues (`f1b935c`, byte-identical outputs) | 1.96 s | 21.8k |
| packed WMMA attention with fused qkv epilogue (`b5761a2`) | 1.53 s | 28.0k |
| causally bit-invariant attention, shared prefix off (`a6f1ab7`) | 1.53 s | 28.0k |
| review fixes, default: no prefix sharing (`195fc2b`; margins byte-identical to the row above) | 1.54 s | 27.7k |
| same with `QWEN3_RERANKER_PREFIX=1` (opt-in, not guaranteed exact; variable removed, sharing is now the default) | 1.47 s | 29.0k |
| final direct-A GEMM (`725b7d0`; byte-identical margins), no prefix sharing | 1.48 s | 28.9k |
| canonical tiling, shared prefix on (default, `d6b01d4`; byte-identical margins) | 1.42 s | 30.1k |
| same with `QWEN3_RERANKER_NO_PREFIX=1` | 1.50 s | 28.4k |
| round 2, bit-identical speed-ups only (norms fused into the O and down GEMMs, attention LDS/VALU balance, one 49,152-token forward, GEMM raster group, padded residual pitch, threaded tokenizing; `f79ca8d`; byte-identical margins, same served dump) | 1.26 s | 33.9k |

For comparison, llama.cpp (Vulkan, Q8_0) on the same hardware needs 3.64 s for this request (3.97 s in the re-measurement
of the day before; [docs/dev/llama_cpp_reference.md](docs/dev/llama_cpp_reference.md)). The default build is 2.6x faster
and uses exact BF16 weights.

Share of the per-path ceiling (GEMM 0.754 s at 50 TFLOPS, attention 0.105 s, elementwise about 0.05 s; best achievable
about 0.83 s), default build at `f79ca8d`: GEMM 72% (the two per-layer row norms now run inside the O and down GEMMs, so
GEMM and elementwise together are 76% of 0.804 s), attention 54%, whole request 66% (it was 68%, 49%, 73%, 58% before
round 2; the same machine and payload measured 1.41 s at the start of the round). The target was 80% per path, 1.05 to 1.1 s;
the remaining gap and what bounds it are in [docs/FORWARD.md](docs/FORWARD.md) and [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Limitations

- **0.6B only.** The kernels are specialised to hidden 1024, 16 query / 8 KV heads, head dim 128, intermediate 3072.
  The probe needs a single `model.safetensors` file. The official 4B and 8B repositories ship sharded weights, so the probe does not claim them and Gufo reports its generic no-provider error. A single-file checkpoint of another shape is claimed and then refused with "unsupported model shape". 4B and 8B are future work ([docs/FORWARD.md](docs/FORWARD.md)).
- **No quantised variant** (Q8_0 or other): the engine uses the official BF16 weights unchanged.
- gfx1151 only; other GPUs and Windows are untested.
- A pair above 8,192 tokens is refused (`kInputTooLong`, HTTP 4xx) unless the request sets `"truncate": true`, which cuts the document's tail like the model card's snippet. With `QWEN3_RERANKER_TRUNCATE=1` every request is truncated (the request's boolean cannot tell an absent flag from false).
- Not yet covered by tests: intra-pair chunking (a pair always runs in one forward), a custom instruction against HF goldens.

## Layout

| Path | What |
| --- | --- |
| `extension.json`, `extension.cmake` | manifest and build |
| `src/` | `config`, `probe` (host), `prompt` (template + tokenizer), `engine` + `hip/` (GPU kernels), `runner`, `provider` |
| `tests/` | probe and prompt (CPU), engine (GPU: accuracy and exactness) |
| `tools/` | standalone build, `rerank_cli`, byte-identity gate, golden builder and comparers, payload, benchmark tables |
| `goldens/` | three golden sets (public text), HF token ids, fp32 reference margins, tolerances |
| `docs/` | `QUALITY.md`, `QUALITY-COMPARISON.md`, `BENCHMARKS.md`, `EXPERIMENTS.md`, `FORWARD.md`; `docs/dev/` holds the raw result files with commands |
| `functional/` | `devlab.json`, `impact.json` for Gufo's functional harness |

## Release history

- 0.1.0: first release; exact scoring, packed GPU forward, canonical tiling with an exact shared prefix, causally bit-invariant attention.

Third-party code: [THIRD_PARTY.md](THIRD_PARTY.md). License: MIT.
