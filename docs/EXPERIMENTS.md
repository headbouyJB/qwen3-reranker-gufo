# Experiments and decisions

Dates are 11-27 to 11-28 (2026). Builds are extension commits; numbers are in `docs/BENCHMARKS.md` and `docs/QUALITY.md`.

## Taken

- **bf16 GEMM inputs with exact BF16 weights.** No weight is rounded; measured drift in QUALITY.md.
- **One batch-invariant GEMM** (128 x 128 tile, K stage 32, 8 waves, strictly sequential K, no split-K), derived from Gufo's
  blocked BF16 WMMA GEMM, for every M. hipBLASLt is about 15% faster at some shapes but its algorithm choice follows M and
  changes bits.
- **Row pitch k + 64** for GEMM operands (weights repacked at load; activations written with the pitch). A pitch that is an
  exact multiple of 2 KB aliases in the memory system and costs about 20% (measured: 16.6 to 28.1 TFLOPS in the GEMM lab).
  Byte-identical outputs.
- **Fused epilogues:** residual add in the O and down GEMMs, SiLU * mul in the gate/up GEMM, qk-norm + RoPE + f16
  K/V/Q fragment writes in the qkv GEMM. Residual and SiLU are byte-identical to the unfused code; the qkv epilogue is part
  of the re-qualification below.
- **Two-row head, last-layer trim:** exact, with tests. The trimmed layer computes its Q through the same fused epilogue as
  the untrimmed layers (K/V through `KvPrepFrag`), so its bits are identical.

## The re-qualification of the attention change (11-28, commit `b5761a2`)

Replaced per-pair launches of Gufo's Qwen3.8 WMMA causal kernel (regenerated at d = 128) by one packed varlen WMMA kernel
per micro-batch with the K/V/Q fragment layouts written by the qkv GEMM epilogue. This deliberately changes bits:

- softmax statistics are updated per 32-key chunk in the base-2 domain (the old kernel: 16 keys, natural exp) and the QK
  sum is one chain of 8 WMMA steps (the old one: two 4-step halves added);
- K is rounded to f16 as `f16(RNE(fp32))` (the previous compiled code fused the last FMA of RoPE with the convert, one
  rounding instead of two: it differed in 0.007% of K values by 1 f16 ulp).

Re-qualification: all three golden sets against `goldens/TOLERANCES.md` (table in QUALITY.md: mean 0.0177 / 0.0205 / 0.0104,
max 0.0705 / 0.0968 / 0.0245, every rule passes; before the change the 120-pair set had mean 0.0193, max 0.0683), and every
guarantee in QUALITY.md (all pass bitwise). New byte baseline: `docs/dev/margins_*.json`. Served 40 x 1,070: 1.96 s to 1.53 s.

## Shared query prefix: not exact with plain WMMA attention, exact after the diagonal VALU step (taken, default on)

The head of the prompt through `<Document>:` is identical for every document of a request (70 to 80 tokens of about
1,070). Running it once per micro-batch saves about 4% of the request. With the old VALU attention it was bit-identical to a
full prefill; with the packed WMMA attention of `b5761a2` it was not, and the first decision was to leave it off:

- **Cause.** `v_wmma` (gfx1151, f16 inputs, fp32 accumulate) does not ignore zero products. The result of a 16-term sum
  depends on the other operand of a term whose first operand is exactly 0. A query row's PV sum therefore sees the V rows
  of keys after the query that sit in the same 16-key group, although their probability is exactly zero.
  `tools/wmma_zero_probe.hip` (kept as the original probe) isolates it: random matrices, one key with P = 0 in every column, changing only its V row
  changes the result in 19,895 of 20,000 trials. A column whose 16 probabilities are all 0 leaves the accumulator
  exactly unchanged for normal or +0 accumulators (0 of 20,000 trials with V up to 500x larger); denormal and -0 accumulators are the exception
  (below).
- **Consequence.** A prefix row's output depended on the first tokens of the document that followed it. In an unshared run
  the last prefix row of query set q02 was identical across the pairs after 8 layers and different after 14. Shared vs full
  prefill differed by up to 0.065 in margin (mean 0.003 to 0.010). Filling the prefix's pad slots with
  a pair's K/V fixed q08 but not q02, q04, q09 and q11.
- **Fix (taken).** Each query's diagonal 16-key group (the group holding its own position, unless it is the group's last key)
  is taken out of the WMMA: its P column is zeroed and its contribution is added on the VALU, `acc = fma(P, V, acc)` over the
  16 keys in a fixed order, into the fp32 output fragment. Every other group is either completely valid or completely
  masked for a query, so no WMMA sum mixes data keys with masked ones. Each row's operation sequence then depends only on
  its own position: the attention is causally bit-invariant, and a prefix computed once equals each pair's full prefill.
- **Result.** Shared prefix == full prefill bitwise on all 20 query sets of g120 and g40 (standalone CLI, `--shared-prefix auto`
  against none; script `docs/dev/pfxscan2.sh`, output `docs/dev/pfxscan_output.txt`) and in the engine test; the served 40 x 1,070 margin dump with `QWEN3_RERANKER_PREFIX=1` (`docs/dev/serve_margins_prefix.txt`; file not kept; the current pair is `serve_margins.txt` / `serve_margins_noprefix.txt`) has the same md5 as the default one (`docs/dev/serve_margins.txt`). All
  other guarantees pass. Cost: attention 204 ms to 219 ms per request; the shared prefix returns 1.53 s to 1.47 s. The
  outputs moved by f16 rounding (mean 0.0167 / 0.0184 / 0.0111, every tolerance passes; QUALITY.md); new byte baseline
  `docs/dev/margins_*.json`.
- **Review decision (superseded by canonical tiling, below): the shared prefix was opt-in, not taken by default** (`QWEN3_RERANKER_PREFIX=1`, variable removed). "Prefix == full" holds
  bitwise on all 21 golden query sets and in the engine test, but it is not exact by proof: it needs every zero-column WMMA of
  the full path to see a normal or +0 accumulator, and the extended probe shows otherwise. `tools/wmma_zero_columns.hip`
  (build: `hipcc --offload-arch=gfx1151 -O2`; output `docs/dev/wmma_zero_columns_output.txt`), P column all +0, 20,000 trials per cell,
  V ordinary / 500x / f16 denormal / +-0 / positive (the V mode changes nothing in the table):

  | Accumulator C | D[:, col] differs from C |
  | --- | --- |
  | ordinary values | 0 of 20,000, every V mode |
  | tiny normals (1e-30 scale) | 0 of 20,000, every V mode |
  | all +0 | 0 of 20,000, every V mode |
  | fp32 denormals (either sign) | 20,000 of 20,000: flushed to +0 |
  | -0 (all, or mixed with +0) | about 20,000 of 20,000: -0 becomes +0 (sign only) |
  | mixture of the above | about 99.7%; about 2.5% of those sign-only |

  Reachability: `o *= corr` followed by contributions that are exactly zero can leave a denormal or -0 in an output
  accumulator (corr underflowing, or o negative with corr 0). That is rare, but it is not excluded by a proof, so under the
  exactness rule the default is no sharing. The default (prefix off) serves the same bits as the opt-in mode on the golden
  payload (`docs/dev/serve_margins.txt` and `docs/dev/serve_margins_noprefix.txt` have the same md5).
  **Planned fix (done, next bullet):** canonical tiling, splitting each pair's query tiles at its own prefix boundary in every path, so
  that a prefix row issues the identical WMMA sequence shared or not; exact by construction, but it changes bits against
  today's full path and needs one re-qualification.
- **Canonical tiling (taken; shared prefix on by default).** Every pair is two attention sequences, [0, B) and [B, n), tiled
  from their own first positions in every path (B = the pair's own boundary, `Engine::Boundary`). A prefix row then sees the
  same tile and the same slot contents shared or not, so "prefix == full" is exact by construction and needs no argument about
  zero columns (`docs/FORWARD.md`, "Canonical tiling"). Result at `d6b01d4`: the byte gate against the previous baseline (`d1`)
  is 0 of 447 margins different (row results do not depend on the tile a row sits in on the golden sets, so no re-baseline and
  the quality table is unchanged); prefix reuse == per-pair prefill bitwise on all 21 query sets in the engine test and on the
  20 g120/g40 sets in the standalone CLI scan (`docs/dev/pfxscan_output.txt`); every other guarantee passes (full and default
  runs); the served dump md5 is `750fe577627a865c76c2b6a91ae6a3a6` with and without the prefix. Cost: the pair's prefix is
  one extra sequence (a second copy of its K/V in the slot space), +1.5% with sharing off (1.48 s to 1.50 s); with sharing on
  the request takes 1.42 s (docs/BENCHMARKS.md). Switches for experiments: `QWEN3_RERANKER_NO_CANON=1` (pre-canonical
  tiling; sharing is then refused), `QWEN3_RERANKER_NO_PREFIX=1`.
- The first, abandoned decision (prefix off, drift tolerance in the test) is in the history of `b5761a2`.

## Not taken (each with its reason)

- **f16 GEMM inputs.** About 4x to 5x lower drift in the CPU emulation but it rounds 75,227 projection weights to f16, so it
  is not exact. A user decision; not taken.
- **hipBLASLt.** Not batch-invariant (algorithm follows M).
- **Early exit, int8/int4 activations, NPU split:** not exact, or later phase.
- **Q as plain f16 rows** (instead of the tile fragment layout): exact but slower in attention (14.2 vs 18.7 TFLOPS).
- **A bigger GEMM wave tile:** needs 128 accumulators plus fragments in 256 VGPRs; the compiler spills (53 to 261 VGPRs) and
  hand scheduling at ISA level was judged not worth the risk. GEMM mainloop 68% of 50 TFLOPS (60% of peak), 64% in the
  served request with epilogues.
- **Shared-prefix pad slots filled with a pair's K/V** to make the shared run match: it fixes some sets only (above).
- **Zeroing the masked V rows per tile:** not possible, the same V rows are valid for the later queries of the tile.

## Open

- Targets are not reached: GEMM 64%, attention 50% and elementwise 69% of their ceilings in the default build (80% was the goal), whole request 56% of the best
  achievable (with sharing, now the default: 68% / 49% / 73%, whole 58%). The bounds named so far: GEMM mainloop LDS fragment-read bandwidth, one barrier per 16 WMMAs and the 256-VGPR
  cap on the wave tile; attention the 239-VGPR register file plus one barrier per 32-key chunk, and the Q-tile prologue.
- The diagonal VALU step is plain fp32 FMA over 16 keys per query; a fragment-level version could halve its LDS reads.
- AddNorm (2 per layer) is not fused into the GEMMs; about 70 ms of the request.
- 4B and 8B shapes.
