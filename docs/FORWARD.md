# Forward pass and numerical contract

This is the contract the engine implements and the tests enforce. The scoring spec is the official model
card's transformers snippet (also `chat_template.jinja`); where llama.cpp differs, the card wins.

## Prompt (what is scored)

For one (query, document) pair, with `instruction` defaulting to
`Given a web search query, retrieve relevant passages that answer the query`:

```
<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n
<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}
<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
```

- The template prefix (39 tokens) and suffix (9 tokens) are tokenized on their own. The body
  (`<Instruct>: ...<Document>: {document}`) is tokenized as one string, with the NFC normalizer and with special-token
  strings parsed. No BOS token.
- The body is cut from the right to `8192 - 39 - 9 = 8144` tokens. The prefix and suffix are always kept, so the
  total is at most 8,192. Following the #1443 contract, a request with `truncate` false (the default) that holds an
  over-length pair returns `kInputTooLong`; `truncate: true` cuts the tail like the card's snippet.
  `QWEN3_RERANKER_TRUNCATE=1` makes truncation the default for requests that do not set the flag.
- Positions run 0..n-1 for every pair. Nothing is padded.

## Score

`l_yes` and `l_no` are the logits of token ids 9693 (`yes`) and 2152 (`no`) at the last position, after the final
RMSNorm. The two rows are rows of the tied embedding matrix (0.6B and 4B; the 8B has its own `lm_head`).

- margin `m = l_yes - l_no`, computed in fp32 from two dot products (the two-row head form, one form on every path);
- returned score `sigmoid(m)` in fp32, by the stable form (`1/(1+e^-m)` for `m >= 0`, `e^m/(1+e^m)` otherwise).

## Precision of every stage

| Stage | Format |
| --- | --- |
| Weights | exact BF16 from the pinned official safetensors (uploaded byte for byte; q/k/v and gate/up are stacked, not converted) |
| Residual stream | fp32 |
| RMSNorm (input, post-attention, qk-norm, final) | fp32 accumulation and arithmetic; the output is rounded to bf16 only where it feeds a GEMM |
| GEMM inputs (normed hidden, attention context, SiLU product) | bf16, rounded to nearest even |
| GEMM accumulate and output | fp32 (WMMA accumulator, sequential K, one fixed tile configuration, no split-K) |
| RoPE (NeoX `rotate_half`, theta 1e6) | fp32; cos/sin from the frequency table `theta^(-2i/128)` rounded to fp32 |
| Q | fp32 out of qk-norm + RoPE; multiplied by 1/sqrt(128) and rounded to f16 once (in the qkv GEMM epilogue, written in the attention tile layout; the Qwen3.8 kernel's rule) |
| K, V | rounded to f16 after qk-norm + RoPE (K) and after the projection (V) |
| Attention P | f16 (the probability is rounded to f16 before the V product; the denominator sums the rounded values) |
| Attention accumulate, softmax | fp32 |
| SiLU, product | fp32 |
| Head, margin, sigmoid | fp32 |

K and V live for one layer only. They are recomputed per layer and overwritten by the next, so memory does not grow
with the layer count.

## Layer order

For every layer: `AddNorm(resid)` (layer 0 only; later layers get their input norm from the previous layer's down GEMM) -> qkv GEMM with a
fused epilogue (qk-norm + RoPE, f16 K/V/Q written in the attention fragment layouts) -> packed causal attention (one launch per
micro-batch, bf16 context) -> O GEMM adding into the fp32 residual, whose epilogue also writes the post-attention norm -> gate/up
GEMM with fused SiLU * mul (bf16 out) -> down GEMM adding into the residual, whose epilogue also writes the next layer's input norm.
The final add is folded into the head kernel in the trimmed case. Operand row pitches are k + 64 (weights are repacked at load) to
avoid a 2 KB aliasing penalty; the fp32 residual rows are padded by 128 bytes for the same reason.

Fused norms. The block of a token tile that finishes last (a per-tile arrival counter, reset by that block; no block ever waits)
normalises the tile's rows from the residual its siblings just wrote, with the arithmetic and the summation order of the separate
row-norm kernel (thread T of 256 sums elements T + 256 i with fma in order i, a xor butterfly over each 32-lane wave, the eight wave
sums added in order); the result is bit-identical (margins and the served dump unchanged). One wave takes one row; its lanes carry
the same 256 chains.

GEMM schedule. A block is 128 features x 256 tokens; blocks run in groups of feature tiles over all token tiles, the group sized by the
weights it keeps resident (8 MiB, 32 tiles at k = 1024). Group, prefetch depth and the micro-batch budget change which block runs when and
what is packed together, never what one output element sums.

Attention: sequences own 32-aligned key slots; query work is a table of 16-query tiles; keys are walked in chunks of 32 from
the start of each sequence, softmax statistics updated once per chunk in the base-2 domain, P rounded to f16, denominator
summed over the rounded values. A sequence's result does not depend on where it sits in the pack. Causal bit-invariance: a `v_wmma` 16-key sum is
not neutral to zero-probability keys, so each query's diagonal 16-key group is taken out of the WMMA (P column zeroed) and
added on the VALU in fixed order; all other groups are fully valid or fully masked for a query (docs/EXPERIMENTS.md).

## Exact savings

- **Varlen packing.** All pairs of a request are one packed forward (up to `max_batch_tokens` = 49,152 tokens per
  forward by default; a longer pair runs alone). Each token attends only inside its own pair.
- **Two-row head.** Only rows 9693 and 2152 of the head matrix are read, once per pair.
- **Last-layer trim.** In the last layer every token still needs K and V, but Q, attention, the O projection, the FFN
  and the head run for each pair's last position only (about 3.1% of the linear FLOPs). Bit-identical to the
  untrimmed layer, because every kernel is batch-invariant (test: `last-layer trim == untrimmed`).

- **Shared prefix (on by default; `QWEN3_RERANKER_NO_PREFIX=1` turns it off).** The template head through `<Document>:`
  (identical for every pair of a request) runs once per micro-batch as its own sequence; each pair's slot range holds copies of
  its K/V. It is bit-identical to a full prefill by construction, because of canonical tiling (below), not by a numerical argument.

## WMMA zero columns: flush and sign of zero

A `v_wmma_f32_16x16x16_f16` whose P column is exactly 0 leaves a *normal* fp32 accumulator and a +0 accumulator bit-exact
(`tools/wmma_zero_columns.hip`, output `docs/dev/wmma_zero_columns_output.txt`). It does not for two accumulator values:
an fp32 **denormal** is flushed to +0, and **-0 becomes +0**. The second is the `fma(0, V, -0)` edge: 0 * V is +0 for
V >= 0, and (+0) + (-0) is +0 under round-to-nearest. The attention accumulator can in principle hold such a value after
`o *= corr`. The diagonal 16-key group is therefore added on the VALU in a fixed order. An argument that two runs agree
"because a zero column changes nothing" holds only for normal or +0 accumulators, so the exactness of the shared prefix does not
rest on it: it rests on canonical tiling, below.

## Canonical tiling (why the shared prefix is exact by construction)

Every pair is two attention sequences, whatever the mode: positions [0, B) and [B, n), where B is the pair's own boundary, the
index just past the first `<Document` `>:` token pair of its ids (`Engine::Boundary`; computable from the pair alone). The
query tiles of each part start at the part's first position (0 and B), the key slots of the second part begin with copies of the
first part's K/V, and each sequence owns its 32-aligned slot range. With sharing, the first part of every pair is one common
sequence computed once and the second part reads copies of its K/V; without sharing, each pair computes its own first part.
Either way a prefix row (position < B) has the same tile (same rows, same last chunk, same chunk loop) over the same slot
contents (its K/V and zero pad beyond B), and a document row has the same tile over the same copies. Both runs therefore
execute identical WMMA and VALU sequences on identical operands: the result is equal bitwise whatever a zero column does to
a denormal or -0 accumulator, because the flush happens identically. K/V rows are batch-invariant, so the prefix's K/V values
are the same whether computed once or per pair. Sharing is used only when every pair's boundary equals the shared length
(`Engine::Score` refuses otherwise; the runner falls back to no sharing).

## Batch invariance (why packing is exact)

A token's result must not depend on its neighbours, on `M`, or on the micro-batch it landed in:

- the GEMM kernel walks K sequentially in a single tile configuration for every `M` (no split-K, no algorithm choice
  that follows `M`); the byte gate and the packing tests (`tests/engine_test.cpp`) check it bit-identical across `M`;
- every reduction (norm sums, softmax statistics, the head dots) has a fixed order that does not depend on the batch;
- there are no float atomics;
- attention key chunks of 32 are counted from the start of each pair, not of the packed buffer, so the chunk boundaries
  are the same wherever the pair sits; masked and pad keys contribute exact zeros and a pair never shares a 16-key group
  with another pair (each sequence starts on a 32-slot boundary).

Why the default mode stays provably exact although a WMMA zero column flushes denormal and -0 accumulators (see "WMMA zero
columns"): each query's tile and chunk sequence depends only on its own sequence (its position, its tile's rows and its
tile's last chunk), so a pair scored alone, packed with others, reordered or split executes the identical operations for
that query, zero-probability columns included, and the flush happens identically in every case. Canonical tiling extends the same
argument to the shared prefix (section above): the tile sequence of a prefix row no longer depends on whether the prefix is
shared.

hipBLASLt was not used: its algorithm choice follows `M`, which changes bits (measured in the phase-1 GEMM study before this extension; not reproduced in this repository).
