# Tolerances for the Qwen3-Reranker extension tests (QUAL, 11-27)

Reference = fp32 margin (`l_yes - l_no`) of the official BF16 weights run as fp32 on CPU, one pair per forward, spec of `notes/B-forward-spec.md`. All numbers [measured] with `goldens/scripts/ref3.py`, `analyze3.py`, `flips.py`; raw data in `results/m1/qual/`. Pairs: 120 (golden_set.json, incl. 3 over-length), 320 (golden_set_40.json, 8 queries x 40 docs), 7 long (golden_set_long.json).

## 1. Evidence: corrected emulation of the planned engine
Emulation (`ref3.py`): Q x scale rounded to f16 before the attention matmul (as `attention_wmma.hip:227-230`), K/V f16, P f16 (unnormalised exp(s-max), divided by the fp32 sum afterwards, as the kernel does), fp32 accumulate; bf16 (or f16) GEMM inputs; **head input fp32**; embedding and tied head unchanged; fp32 norms, RoPE, residual, softmax. Scale is 128^-0.5 (the kernel's constant is 1/16 for d=256 and needs changing for d=128).

| vs fp32 | pairs | \|dmargin\| mean / p99 / max | top-1 | tau mean (min) | top-5 / top-10 overlap | pair-order flips (max fp32 gap of a flipped pair) |
|---|---|---|---|---|---|
| **bf16 GEMM inputs, exact BF16 weights** (`c_bf16`) | 120 | 0.0153 / 0.045 / 0.047 | 12/12 | 0.991 (0.933) | 5.00/5 | 1 of 540 (0.019) |
| same | 320 (40-doc) | 0.0195 / 0.061 / 0.075 | 8/8 | 0.996 (0.992) | 5.00/5, 10.00/10 | 12 of 6,240 (0.050) |
| bf16, P normalised before f16 (sensitivity) | 120 | 0.0172 / 0.053 / 0.067 | 12/12 | 0.991 (0.933) | 5.00/5 | not run |
| **f16 GEMM inputs + Linear weights rounded to f16, tied embedding/head exact** (`c_f16w`) | 120 | 0.0040 / 0.016 / 0.0165 | 12/12 | 0.994 (0.933) | 5.00/5 | 0 of 540 |
| same | 320 | 0.0038 / 0.014 / 0.021 | 8/8 | 0.998 (0.995) | 4.88/5 (min 4), 10.00/10 | 5 of 6,240 (0.0063) |
| llama.cpp Q8_0 (Vulkan, for scale) | 320 | 0.129 / 0.59 / 0.74 | 8/8 | 0.968 (0.928) | 4.75/5 (min 4), 9.88/10 (min 9) | 100 of 6,240 (0.49) |

Long pairs (same tokens in every engine; 8,192-token pairs = 8,144 body cap):

| pair | tokens | fp32 margin | bf16 dm | f16w dm | llama Q8_0 dm |
|---|---|---|---|---|---|
| q10-d1 / d2 / d6 (all cut to the cap, identical text) | 8,192 | 4.4244 | +0.0096 | -0.0012 | +0.0114 |
| ladder prefixes of docs/internal/server.md | 1,072 / 2,096 / 4,144 / 6,192 | 6.74 / 6.01 / 5.09 / 5.06 | +0.029 / +0.029 / -0.006 / +0.007 | -0.002 / -0.005 / +0.002 / -0.004 | -0.295 / -0.188 / +0.052 / +0.038 |

Findings:
- Drift does not grow with length (8K pairs are no worse than 1K ones). The three over-length pairs reproduce the original q10-d1/d2/d6 fp32 margin exactly (4.42436), so the cut-by-decode goldens are token-identical to the originals.
- The corrected emulation is a little *better* than the earlier plan_bf16 (0.0153 vs 0.021 mean, 120 pairs): leaving the head input in fp32 helps more than rounding Q hurts. For f16w it is 0.0040 vs 0.0031 (the earlier run also rounded the head, so was not comparable).
- Worst-pair gaps: a bf16 engine can reorder two docs only when their fp32 margins are within about 0.05 (max seen); f16w within 0.0063. llama.cpp Q8_0 reorders pairs up to 0.49 apart.
- **Dtype-decision input:** both are far inside Q8_0 (bf16 ~7-9x lower mean drift, f16w ~30x). f16w is ~4-5x better than bf16 but changes 75,227 Linear weights (all |w| <= 7.6e-6) plus 21,906 in the tied matrix if that were rounded (it is not, here); bf16 keeps every BF16 weight exact. Ranking quality is not a differentiator: both preserve top-1 8/8 and 12/12, top-10 sets exactly. Recommendation stands: bf16 as default, f16 stays an EXPERIMENTS.md option.

## 2. Tolerances to use (engine vs fp32 reference)
Derived as roughly 2x the worst value seen in the bf16 emulation, so a correct bf16 engine passes with room for kernel differences (online-softmax order, accumulation order), while any real defect (wrong template, token or truncation mistake, wrong scale, bad mask) is far outside. The EXT agent's first packed forward measured mean 0.0174 / max 0.066 (120 pairs), consistent with the emulation.

Per-pair margin, `|margin_engine - margin_fp32|`, on the golden sets (120, 40-doc, long):
- **hard limit, every pair: <= 0.15** (emulation max 0.075; Q8_0 max 0.74).
- **mean over the set: <= 0.030** (emulation 0.015-0.020).
- **p99: <= 0.10** (emulation 0.045-0.061).
- **long pairs (>= 1,000 tokens, incl. 8,192): <= 0.10** (emulation max 0.029).
- If the engine runs the f16 path, tighten to 0.05 hard / 0.010 mean (emulation 0.021 / 0.004).
- P(yes) is derived: |dP| <= 0.25 x |dmargin| is implied; do not give P its own absolute tolerance (it saturates).

Rank agreement, per query, using fp32 margins as truth (do NOT demand an exact tau on tiny sets; near-ties legitimately swap):
- **Gap rule (primary):** for every pair of documents whose fp32 margins differ by more than **0.15**, the engine must keep the fp32 order. Equivalently, an order flip is allowed only inside a 0.15 band (emulation flips: <= 0.05).
- **Top-1:** equal to fp32 top-1, unless the fp32 top-2 gap is below 0.15 (then either is accepted). Expect 12/12 and 8/8.
- **Top-k sets (k = 5, 10 on the 40-doc set):** the sets may differ only by documents whose fp32 margin is within 0.15 of the k-th/(k+1)-th boundary. Expect 5/5 and 10/10 exactly on this set.
- **Kendall tau, 40-doc queries:** >= 0.98 per query (emulation min 0.992; Q8_0 min 0.928, mean 0.968, so this separates the engine from Q8_0). For the 10-doc sets use only the gap rule (tau min 0.933 there comes from one near-tie swap in a 7-pair query).
- **Order-independent data:** a doc's score must not depend on its batch neighbours or position: engine margins for the same pair, run alone, in a packed batch and in a shuffled batch, must be **bit-identical** (this is the batch-invariance contract, not a tolerance).

Not tolerances (exact):
- Token counts equal the HF reference on every pair (116 of 117 for llama.cpp; the NFD doc q08-d9 must give 705, llama.cpp gives 717).
- The three over-length pairs return the same margin (identical tokens): bit-identical to each other.
- Exactness gate for speed changes stays byte-identical fp32 margin dumps against the previous build, regardless of the tolerances above.

## 3. llama.cpp Q8_0 notes (task 3)
- `-c 65536 -np 8` gives n_ctx_slot = 8,192 exactly and **rejects the 8,192-token pairs** (HTTP 400 "request (8192 tokens) exceeds the available context size (8192)"): the slot needs more than the prompt. Use `-c 73728 -np 8` (9,216 per slot); also `-b 8192 -ub 8192` (the reranking path needs the whole prompt in one ubatch).
- With that, all 7 long pairs and all 320 40-doc pairs score; token counts equal the reference (8,192 = 8,144 + 48; ladder 1,072/2,096/4,144/6,192 = body + 48). 8K pairs take about 1.15 s each on the Vulkan build (`llama.cpp-ink` build-vk, commit e412c6f46).
- Q8_0 drift on the long pairs is small (<= 0.05 above 4K tokens, up to 0.29 at 1K); its error is not length-driven, it is a quantisation error that is largest on a few pairs.
