# llama.cpp reference points

Not measured by this repository's tools; recorded here so the README comparison has a source.

- Hardware: the same Strix Halo APU as `docs/BENCHMARKS.md`.
- Engine: llama.cpp (Vulkan build), `Qwen3-Reranker-0.6B` Q8_0 GGUF, `--reranking`, the server scores the 40 pairs as 40
  serial graphs.
- Payload: the same 40 documents (the server reports 42,765 prompt tokens for it).
- Times: **3.64 s** (best run of the earlier phase-1 measurements; flags in the project notes, not reproduced here) and
  **3.97 s** (re-measured the day before the work in this repository). Stage split of the 3.97 s run: GEMM 65% of GPU time
  at 16.2 TFLOPS, attention 19% at 7.6, elementwise 16% (all fp32), about 15% idle.
- A HIP build of the same engine needs 5.78 s.
- Quality against the fp32 reference is in `goldens/TOLERANCES.md` section 1 (320-pair set: mean 0.129, p99 0.59, max 0.74).
