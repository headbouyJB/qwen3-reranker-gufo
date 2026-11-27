# Round 2 (bit-identical speed-ups): commands and raw numbers

Machine: the build machine (one Strix Halo, gfx1151, ROCm 7.14), GPU dedicated. Every row of `docs/BENCHMARKS.md` after "round 2 start" was measured
with the commands below at the commit named in its row. Environment variables stand for local paths: `WORK_ROOT` (scratch and build
directory), `MODEL_DIR` (parent of the BF16 model directory), `RR_DOCS_DIR` (the Markdown payload source), `GUFO_SRC`, `EXT_SRC`.

## Gate (run for every kept step)

```
tools/gate.sh <tag>                               # builds the standalone engine, dumps the fp32 margins of g120, g40, long
python3 tools/bytecmp.py <tag> <baseline-tag> $OUT   # byte comparison of the `bits` of every margin: 0 of 447 may differ
tools/build_gufo.sh                               # in-tree Gufo build with the extension
QRR_TEST_FULL=1 tools/run_gufo_tests.sh           # probe, prompt, engine tests, every guarantee (full)
QRR_TEST_FULL=0 tools/run_gufo_tests.sh           # the default CTest configuration
QWEN3_RERANKER_PROFILE=1 QWEN3_RERANKER_MARGIN_DUMP=<dump> tools/serve_bench.sh   # served 40 x 1,070, two server runs per tag
bash docs/dev/pfxscan2.sh                         # prefix reuse == per-pair prefill, 20 query sets (end of the round)
```

Baseline for the byte gate: the published state (`d00b7c0`); `docs/dev/margins_*.json` are unchanged by round 2 (every tag compared equal, and the
three files are byte-identical to the dumps of the final build). The served dump md5 is `750fe577627a865c76c2b6a91ae6a3a6` for every tag, with and
without `QWEN3_RERANKER_NO_PREFIX=1`, and for the 10-document payload (`RR_N=10`) md5 `62b5a9e28af52709fc13dfa43604e3f3` for the start and final builds alike.

## Results of the final build (`f79ca8d`)

- Gate: g120 0 of 120, g40 0 of 320, long 0 of 7 differ (`docs/dev/margins_*.json` are the final dumps).
- Engine test, full and default: PASS (`docs/dev/engine_tests.txt`, `docs/dev/engine_tests_default.txt`), including every guarantee (packed == alone,
  reversed and shuffled order, request split, micro-batch budgets 1,300 and 4,000, trim == untrimmed, prefix reuse == per-pair prefill, cancel).
- CLI prefix scan: 20 of 20 query sets 0 differ (`docs/dev/pfxscan_output.txt`).
- Served 40 x 1,070: 1.261 / 1.261 s (two server runs, warm requests 2 and 3, `docs/BENCHMARKS.md`); a later run at the same commit gave 1.248 s and the
  run-to-run spread over the day was about 0.01 s. Start of the round measured again: 1.410 / 1.412 s. 10 documents (10,674 tokens): 0.327 s against 0.359 s.
  `QWEN3_RERANKER_NO_PREFIX=1`: 1.324 s.

## Variants measured and not kept (timing builds; the source is described in `docs/EXPERIMENTS.md`, Round 2)

All through the same serve command; "stage" is the profile line of the second server run.

| Variant | Stage ms / request |
|---|---|
| fused norm, prefetch depth 2 / depth 3 / no norm work (counter only) / no fence / `noinline` norm | O 176 / 172 / 166 / 166 / 196; down 241 / 231 / 226 / 225 / 265 |
| attention, diagonal step removed (timing only) | 198.6 (against 215.1) |
| attention, `o *= corr` skip | 211.6 |
| attention, mask selects behind a scalar branch | 206.1 |
| attention, V full read / V+K full / V full + K every other chunk / first four chunks / one q head | 197.9 / 216.3 / 196.0 / 202.8 / 204.7 |
| attention, eight diagonal chains together | 195.9 (against 196.4) |
| qkv, K/V stores and K arithmetic removed (timing only) | 301.7 (against 333.6) |
| qkv, transposing V store / with a dense row-to-slot table / two rows interleaved | 342.1 / 351.4 / 341.1 (against 331 to 334) |
| micro-batch tokens 16,384 / 22,000 / 24,000 / 32,768 / 45,000 (request s) | 1.326 / 1.301 / 1.299 / 1.295 / 1.281 |
| GEMM raster group 4 / 8 / 16 / 24 / 32 / 48 (request s) | 1.379 / 1.29 / 1.259 / 1.257 / 1.253 / 1.251 |
| residual pitch +256 bytes instead of +128 (O / down ms) | 163.4 / 213.8 against 161.4 / 212.7 |
