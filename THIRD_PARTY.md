# Third-party code and data

| What | Where it is used | Source | License |
| --- | --- | --- | --- |
| Blocked BF16 WMMA GEMM: fragment-order staging, WMMA math, strictly sequential K (the batch-invariance recipe) | `src/hip/rr_gemm.hpp` (derived from `BlockedBf16Wmma`; the direct-A pipeline, tile configuration, row-pitch handling and epilogues are ours; the WMMA math, staging order and exactness argument come from Gufo) | gufo-org/gufo `tools/bench/bf16_gemm_bench.hip` (`BlockedBf16Wmma`) at `c14cef2d` | MIT |
| Qwen3.8 WMMA causal attention kernel: Q x scale rounded to f16, K/V and P in f16, fp32 accumulation, online softmax structure | `src/hip/rr_attn.hpp` (packed varlen tile table, 32-key base-2 chunks, LDS staging and fragment layouts are ours) | gufo-org/gufo `src/families/qwen/kernels/attention_wmma.hip` at `c14cef2d` | MIT |
| Qwen tokenizer (`gufo::qwen_family`, `QwenTokenizer`) | linked, not copied (`src/prompt.cpp`); needs gufo-org/gufo #1442 | gufo-org/gufo (Gufo `main`, which has #1442 and #1443; built at `f79f98a0`) | MIT |
| Golden documents | `goldens/*/pairs.json` | Heading-delimited sections of Gufo's MIT-licensed `docs/**/*.md` at commit `c14cef2d`, verbatim except the documents whose `edit` field is set in `goldens/*/PROVENANCE.json` (7 in g120, all 7 of the long set: whole files or cuts of one); source file and section index per document are in that file; queries are original. Some passages quote paths from Gufo's public docs (for example `/home/<name>/...`); they are public text, not paths of this project's machines | MIT |
| Qwen3-Reranker-0.6B weights and tokenizer | not shipped; the model recipe in `extension.json` pins them | Hugging Face `Qwen/Qwen3-Reranker-0.6B` at `e61197ed45024b0ed8a2d74b80b4d909f1255473` | Apache-2.0 |
| fp32 reference margins | `goldens/*/ref_fp32.json` | our transformers run (see `goldens/*/PROVENANCE.json`) on the official weights | n/a (numbers) |

`src/hip/rr_kvprep.hpp` (K/V preparation into the fragment layouts) and the qkv epilogue of `rr_gemm.hpp` share the extension's own qk-norm + RoPE function in `src/hip/rr_rope.hpp`.
The reference implementation for scoring semantics is the model card's transformers snippet; llama.cpp (MIT) was read
for comparison only and no llama.cpp code is copied.

## Gufo licence (applies to the copied GEMM and attention code and the golden text)

Copyright (c) 2026 gufo contributors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
