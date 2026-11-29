# Quality

Reference: transformers fp32 (`Qwen3ForCausalLM`, `dtype=float32`, sdpa), one pair per forward, no padding, on the
official BF16 weights (`goldens/*/PROVENANCE.json`). Compared on the margin `l_yes - l_no`, not on the saturating
probability. Three golden sets, all public text: 120 pairs in 12 query sets (2 truncated at the 8,192-token cap; q10-d2 is exactly 8,192), 320 pairs
(8 queries x 40 documents), and 7 long pairs (1,072 to 8,192 tokens). Tolerances and their derivation:
`goldens/TOLERANCES.md`.

## Tolerances (engine vs fp32 reference)

| Rule | Limit |
|---|---|
| every pair, `abs(margin - fp32 margin)` | <= 0.15 |
| mean over a set | <= 0.030 |
| p99 over a set | <= 0.10 |
| pairs of >= 1,000 tokens | <= 0.10 |
| gap rule: documents whose fp32 margins differ by more than 0.15 keep the fp32 order | no violation |
| top-1 equals fp32 top-1 (unless the fp32 top-2 gap is below 0.15) | all queries |
| top-5 and top-10 sets (outside 0.15 of the cutoff) | equal |
| Kendall tau on 40-document queries | >= 0.98 |
| token counts equal the Hugging Face reference | every pair (the NFD pair is 705 tokens) |

## Results

Command: `QRR_TEST_FULL=1 MODEL_DIR=<models>/qwen3-reranker-0.6b-bf16 GOLDEN_DIR=<repo>/goldens qwen3_reranker_engine_test`
(or `tools/run_gufo_tests.sh`); log `docs/dev/engine_tests.txt` on a Gufo build merging
gufo-org/gufo #1443 `383548b1` and #1442 `bd961cbf`. Rebuilt on upstream `main` at `f79f98a0` (which has both): all
three tests pass, the 447 golden margins are bit-identical to the previous build, and serving the 40-document payload takes 1.25 s as before.

| Set | Pairs | mean | p99 | max | long pairs max | Rank rules |
|---|---|---|---|---|---|---|
| g120 | 120 | 0.0167 | 0.0638 | 0.0675 | 0.0038 | gap violations 0, top-1 12/12, top-5/10 exact |
| g40 | 320 | 0.0184 | 0.0569 | 0.0999 | 0.0000 (none >= 1,000 tokens) | gap violations 0, top-1 8/8, top-5/10 exact, tau mean 0.9949 min 0.9897 |
| long | 7 | 0.0111 | 0.0261 | 0.0261 | 0.0261 | gap violations 0, top-1 equal |

Every row passes every tolerance. For scale, llama.cpp with Q8_0 weights against the same reference on the 320-pair
set: mean 0.129, p99 0.59, max 0.74, tau mean 0.968 (`goldens/TOLERANCES.md` section 1), and its NFD document has 717
tokens against 705.

The numerics are the contract in `docs/FORWARD.md`. Two attention changes moved the outputs by f16 rounding only; the table above is the latest
re-qualification (`docs/EXPERIMENTS.md`).

## Exactness guarantees (bit-exact, every one with a test)

The first line of each log in `docs/dev/` (`engine_tests.txt`, `engine_tests_default.txt`, `pfxscan_output.txt`, `wmma_zero_columns_output.txt`) names the commit it was produced at; `serve_results.json` records the commit per entry.

All in `tests/engine_test.cpp` (run with `QRR_TEST_FULL=1`) and `tests/prompt_test.cpp`, default configuration.

| Guarantee | Test line |
| --- | --- |
| a pair packed with others equals the pair alone | `packed == alone (16 pairs)` |
| document order does not matter | `reversed document order`, `shuffled document order, seed 1/2` |
| any split of a request into calls gives the same scores | `request split in two at 1, 5, 8, 15` |
| any micro-batch budget gives the same scores | `microbatch budget 1300 tokens`, `... 4000 tokens` |
| the trimmed last layer equals the untrimmed one | `last-layer trim == untrimmed` |
| a cancelled request reports cancelled and does not change the next request | `cancelled request reports kCancelled`, `request after a cancelled one is unchanged` |
| packing/determinism at full length: the three `-cut` pairs end up as the same 8,192 tokens and score identically (full mode only; N/A otherwise) | `packing/determinism: the same 8,192 tokens at different pack positions return identical margins` |
| separately tokenized prefix equals the in-document prefix; ids equal HF for every golden pair; NFD pair = 705 tokens; truncation keeps the suffix | `tests/prompt_test.cpp` |
| the shared query prefix (on by default), computed once per micro-batch, equals the per-pair prefill bitwise, **exact by construction** (canonical tiling: the prefix rows run identical tiles and WMMA sequences either way, `docs/FORWARD.md`); both modes are also compared on the data | `g120/g40/long: prefix reuse == full prefill` (all 21 query sets of the three sets; the standalone-CLI scan of the 20 g120/g40 sets is `docs/dev/pfxscan_output.txt`), and the served dump is identical with `QWEN3_RERANKER_NO_PREFIX=1` (`docs/dev/serve_margins_noprefix.txt`, same md5 as the default `docs/dev/serve_margins.txt`) |

Speed changes are gated on byte-identical margin dumps of all three sets against the previous build
(`tools/gate.sh <tag>`, the margin dumps of the default configuration, then `tools/bytecmp.py <old> <new>`). The current baseline is in
`docs/dev/margins_{g120,g40,long}.json` (bit patterns in the `bits` field) and `docs/dev/serve_margins.txt` (the served
40 x 1,070 request).

## Why the prefix guarantee needs a VALU step and canonical tiling

A gfx1151 `v_wmma` 16-term sum is not neutral to a term whose probability is exactly 0: the V of that key changes how the
other terms round. A query row would then depend on the V of later keys that share its 16-key group, and a prefix
computed once could not equal each pair's full prefill. The attention kernel therefore takes each query's diagonal
16-key group out of the WMMA (its probability column is zeroed, which leaves the accumulator exact for normal or +0 accumulators) and adds it on the
VALU in a fixed order (`docs/EXPERIMENTS.md`). Probes: `tools/wmma_zero_probe.hip`, `tools/wmma_zero_columns.hip`. The zero column is exact
only for normal or +0 accumulators, so the prefix guarantee does not rely on it but on canonical tiling.

## Not covered (stated, not claimed)

Intra-pair chunking (a pair always runs in one forward up to 8,192 tokens), a custom instruction against HF goldens,
4B and 8B, other GPUs.
