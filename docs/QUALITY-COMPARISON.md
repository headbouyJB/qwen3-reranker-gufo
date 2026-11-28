# Quality comparison against four other rerankers

This page compares Qwen3-Reranker-0.6B, the model this extension serves, with four other open rerankers on ranking
quality and on compute cost. It is measurement only: every number comes from the raw per-pair scores in
`docs/dev/eval1/` and can be rebuilt with the scripts in `tools/eval1/`. For how closely the extension reproduces its
own fp32 reference, see [QUALITY.md](QUALITY.md); this page asks a different question, which is how the model itself
compares with the alternatives.

## Short version

- No smaller model beats Qwen3-Reranker-0.6B significantly on any dataset. bge-reranker-v2-m3,
  gte-reranker-modernbert-base and mxbai-rerank-base-v2 all land within noise of it, and bge-reranker-v2-m3 is never
  ahead of it.
- The only significant gain over Qwen3-Reranker-0.6B is Qwen3-Reranker-4B on the 8-query golden set g40 (nDCG@10
  +0.036, paired 95% CI +0.012 to +0.076), at about 7.5 times the FLOP per request. On SciFact the 4B's +0.020 is not
  significant (CI -0.002 to +0.044), and on g120 there is no difference.
- gte-reranker-modernbert-base matches Qwen3-Reranker-0.6B within noise on every set (+0.012 on g40, -0.014 on g120,
  +0.014 on SciFact, all CIs include 0) at about one third of the FLOP.
- The samples are small (8, 12 and 100 queries). "Not significant" here means "cannot tell", not "equal". Paired CI
  half-widths are about 0.02 to 0.03 nDCG on SciFact, so differences below that cannot be resolved.

## What was compared

| Key | Model | Hugging Face id | Revision | Parameters |
|---|---|---|---|---|
| qwen06 | Qwen3-Reranker-0.6B | `Qwen/Qwen3-Reranker-0.6B` | `e61197ed45024b0ed8a2d74b80b4d909f1255473` (the weights this extension pins, `models.lock.json`) | 596 M |
| qwen4b | Qwen3-Reranker-4B | `Qwen/Qwen3-Reranker-4B` | `22e683669bc0f0bd69640a1354a6d0aebcfeede5` (the head of 2026-04-16) | 4,022 M |
| bge | bge-reranker-v2-m3 | `BAAI/bge-reranker-v2-m3` | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` | 568 M |
| gte | gte-reranker-modernbert-base | `Alibaba-NLP/gte-reranker-modernbert-base` | `f7481e6055501a30fb19d090657df9ec1f79ab2c` | 150 M |
| mxbai | mxbai-rerank-base-v2 | `mixedbread-ai/mxbai-rerank-base-v2` | `3ea9d4dffa7d12a4f366be8e275c349de9fc9865` | 494 M |

Revisions are the commits the downloaded snapshots resolved to. Parameter counts (`docs/dev/eval1/params.json`) are from the loaded checkpoints. No model was
run with `trust_remote_code`.

## How each model was scored

These are reference-implementation scores: PyTorch and `transformers` on the CPU in fp32, one model at a time. They
are not scores from the Gufo extension. The extension scores the 0.6B model with bf16 GEMM inputs and fp32
accumulation and is held to the tolerances in `goldens/TOLERANCES.md` against the same kind of fp32 reference, so its
margins differ from the fp32 numbers used here by no more than those tolerances (see [QUALITY.md](QUALITY.md)). The
Qwen3-Reranker-0.6B scoring code in this comparison reproduces the stored fp32 golden margins (`ref_fp32.json`) to
within 3.3e-5 on all 320 g40 pairs (mean 4e-6) and to within 2.1e-5 on the 117 g120 pairs that the 1,024-token cap
does not cut, so it is that same reference. (The three cut g120 pairs differ from the stored margins, which use the
8,192 cap, as expected.) Software: torch 2.15.0 (CPU), transformers 5.24.1, `rank_bm25` 0.2.2.

Ranking needs only a monotone score, so every model's raw logit or margin is used with no sigmoid. Every model's input is
capped at 1,024 tokens (the extension's own cap is 8,192). What the cap covers follows each model's format: the
Instruct, Query and Document body for the Qwen models, the whole pair for bge and gte, and the document only for mxbai.

| Model | Pair format | Score |
|---|---|---|
| Qwen3-Reranker-0.6B, 4B | the model card's yes/no chat prompt: system message ("Judge whether the Document meets the requirements ... the answer can only be yes or no"), then `<Instruct>: ...`, `<Query>: ...`, `<Document>: ...`, then the empty think block; instruction "Given a web search query, retrieve relevant passages that answer the query"; loaded with `AutoModelForCausalLM` | logit(`yes`) - logit(`no`) at the last position |
| bge-reranker-v2-m3 | `AutoModelForSequenceClassification` on the (query, document) pair, `max_length` 1,024 pair tokens (so the query counts against the cap here) | the single logit |
| gte-reranker-modernbert-base | `AutoModelForSequenceClassification` on the pair, `max_length` 1,024 pair tokens (the model supports 8,192) | the single logit |
| mxbai-rerank-base-v2 | Qwen2 chat prefix, `query: ...` then `document: ...`, the package's relevance task prompt, no instruction; re-implemented from the `mxbai-rerank` 0.1.6 package source (the downloaded model directory has no chat template for sentence-transformers `CrossEncoder` to use), not run through the package | logit(`1`) - logit(`0`) |

Pairs over the cap keep their first 1,024 body tokens. Truncated pairs are flagged in each raw file (`truncated`).
g40: 0 for every model except bge (3, because its cap includes the query). g120: 3 for every model (the three
over-length documents). SciFact (2,000 pairs per model): qwen06 14, qwen4b 14, bge 11, gte 8, mxbai 9.

## Datasets and metrics

- **g40** (`goldens/g40`): 8 queries times 40 documents (320 pairs), graded 2 / 1 / 0 (11 / 21 / 288 documents). 2
  answers the query, 1 is adjacent, 0 is not judged relevant; the labels are one author's judgement over public text
  (see `goldens/g40/PROVENANCE.json`).
- **g120** (`goldens/g120`): 12 queries times 10 documents (120 pairs), graded 2 / 1 / 0 (32 / 18 / 70). It contains
  the three over-length documents, which are cut to 1,024 tokens here.
- **BEIR SciFact test**: the official `scifact.zip` (5,183 abstracts, 300 test queries with binary relevance
  judgements). BM25 Okapi (`rank_bm25`, lowercase alphanumeric tokens, title + ". " + abstract) retrieves the top 20
  documents for each query and each model reranks those 20. 100 of the 300 queries are used, drawn with
  `random.Random(1128).sample` over the query ids sorted numerically (the ids, sorted numerically
  rather than in draw order, are in `docs/dev/eval1/scifact_sub100_qids.txt`); that is 2,000 pairs per model.
- **nDCG@10** with gain 2^g - 1. On the golden sets the ideal ordering comes from the candidate pool. On SciFact the
  ideal comes from all relevance judgements (the BEIR convention), so a query whose relevant documents are missing
  from the BM25 top 20 is penalised for every model alike; an ideal from the top 20 only would be 0.008 to 0.010
  higher for each model.
- **Confidence intervals**: queries are the resampling unit; 10,000 bootstrap resamples, seed 1128, percentile 95%
  interval. Paired differences resample the same queries for both models. `*` marks a paired interval that excludes 0.
- top-1 (the top-ranked document has the query's maximum grade; for SciFact, is relevant) and MRR are not in the
  tables below; `analyze.py` prints them. On the golden sets MRR is 1.000 for every model, so it carries no
  information there.

## Results

nDCG@10 with 95% bootstrap CIs. The SciFact column covers the same 100 queries for all five models.

| Model | g40 (8 queries) | g120 (12 queries) | SciFact (100 queries) |
|---|---|---|---|
| Qwen3-Reranker-0.6B | 0.852 [0.816, 0.887] | 0.957 [0.932, 0.978] | 0.739 [0.666, 0.808] |
| Qwen3-Reranker-4B | 0.888 [0.843, 0.933] | 0.956 [0.924, 0.982] | 0.759 [0.685, 0.828] |
| bge-reranker-v2-m3 | 0.819 [0.779, 0.864] | 0.943 [0.909, 0.974] | 0.738 [0.663, 0.809] |
| gte-reranker-modernbert-base | 0.864 [0.825, 0.900] | 0.943 [0.908, 0.974] | 0.753 [0.681, 0.822] |
| mxbai-rerank-base-v2 | 0.858 [0.823, 0.894] | 0.952 [0.924, 0.978] | 0.746 [0.676, 0.816] |
| BM25 alone (top 20) | n/a | n/a | 0.633 [0.557, 0.706] |

BM25 on all 300 SciFact test queries: nDCG@10 0.652 [0.607, 0.696], recall@20 0.831 [0.790, 0.872]. The recall@20 is
the ceiling for reranking 20 candidates. On the 100-query subset recall@20 is 0.848.

### Paired nDCG@10 difference against Qwen3-Reranker-0.6B

Positive means the model is ahead of Qwen3-Reranker-0.6B. `*` = the paired 95% CI excludes 0.

| Model | g40 | g120 | SciFact |
|---|---|---|---|
| Qwen3-Reranker-4B | +0.036 [+0.012, +0.076] * | -0.001 [-0.018, +0.012] | +0.020 [-0.002, +0.044] |
| bge-reranker-v2-m3 | -0.033 [-0.075, +0.006] | -0.014 [-0.035, +0.005] | -0.001 [-0.034, +0.032] |
| gte-reranker-modernbert-base | +0.012 [-0.030, +0.049] | -0.014 [-0.038, +0.007] | +0.014 [-0.009, +0.039] |
| mxbai-rerank-base-v2 | +0.006 [-0.036, +0.046] | -0.005 [-0.018, +0.007] | +0.008 [-0.011, +0.028] |

Among the other pairs, on g40 the 4B is also significantly ahead of bge-reranker-v2-m3 and mxbai-rerank-base-v2, and
bge-reranker-v2-m3 is significantly behind gte-reranker-modernbert-base and mxbai-rerank-base-v2. No other pairwise
difference excludes 0 on any set (the full matrices are in the `analyze.py` output).

### Rerankers against BM25 (SciFact, paired nDCG@10 gain over the BM25 order)

| Model | Gain over BM25 |
|---|---|
| Qwen3-Reranker-0.6B | +0.106 [+0.053, +0.159] |
| Qwen3-Reranker-4B | +0.126 [+0.074, +0.180] |
| bge-reranker-v2-m3 | +0.105 [+0.060, +0.155] |
| gte-reranker-modernbert-base | +0.120 [+0.068, +0.171] |
| mxbai-rerank-base-v2 | +0.113 [+0.067, +0.163] |

All five improve on BM25 (each interval excludes 0), by 0.105 to 0.126. They are not distinguishable from one another.

## Compute cost

FLOP estimate for one request of 40 documents of 1,070 tokens each (42,800 tokens), the shape used in
[BENCHMARKS.md](BENCHMARKS.md). Linear cost is 2 times the non-embedding parameters times the tokens; attention cost
adds QK^T and AV (causal for the Qwen-architecture models, bidirectional for bge and gte; gte uses sliding-window
attention in most layers, so its attention figure is an upper bound). The CPU column is the measured fp32 throughput
of this comparison (30 threads) applied to the same token count. It is an estimate for that CPU, not a GPU number and
not the extension's speed.

| Model | Non-embedding params | TFLOP per request | Relative to 0.6B | Estimated CPU s per request |
|---|---|---|---|---|
| Qwen3-Reranker-0.6B | 440 M | 43.0 | 1.0x | 42 |
| Qwen3-Reranker-4B | 3,634 M | 324.5 | 7.5x | 274 |
| bge-reranker-v2-m3 | 312 M | 31.2 | 0.73x | 24 |
| gte-reranker-modernbert-base | 111 M | 12.6 | 0.29x | 13 |
| mxbai-rerank-base-v2 | 358 M | 32.6 | 0.76x | 36 |

The bge and gte throughputs come from length-sorted batches of 8 and the others from single sequences, so the CPU
column mixes two batching styles. `tools/eval1/flops.py` prints the FLOP table.

## Caveats

- Small samples: 8, 12 and 100 queries. The golden sets are ours, with labels from one author's judgement, and g120 is
  at the ceiling (0.943 to 0.957), so it cannot separate the models.
- One instruction (the Qwen model card default) and no per-dataset tuning for any model; mxbai-rerank-base-v2 was run
  with its package prompt and no instruction.
- A 1,024-token cap for all models; the few longer documents lose their tails (counts above).
- mxbai-rerank-base-v2 is a re-implementation of the package recipe, not a run through the package.
- fp32 on CPU only. Quantised or bf16 variants of any model are not covered here; the extension's own bf16 error
  against fp32 is measured in [QUALITY.md](QUALITY.md).
- Only 100 of the 300 SciFact test queries (a random draw) were scored, and BM25 is `rank_bm25`, not the BEIR
  reference BM25, so absolute numbers are not comparable with published BEIR tables.

## Reproduce

Run from the repository root; paths are examples.

```sh
# 1. the SciFact data (not stored in this repository)
curl -LO https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip && unzip scifact.zip -d data
pip install torch transformers rank_bm25 numpy

# 2. rebuild the inputs (BM25 top 20, the 100-query subset first, and the golden pairs); the scifact_meta.json it
#    writes is identical to docs/dev/eval1/scifact_meta.json
mkdir -p work/inputs && python3 tools/eval1/prep.py data/scifact goldens work/inputs

# 3. score (CPU, fp32). MODEL_ROOT holds one directory per model:
#    Qwen3-Reranker-0.6B, Qwen3-Reranker-4B, bge-reranker-v2-m3, gte-reranker-modernbert-base, mxbai-rerank-base-v2
MODEL_ROOT=/path/to/models tools/eval1/run_all.sh work/inputs work/scores 30

# 4. tables from the committed scores (or from work/scores)
python3 tools/eval1/analyze.py docs/dev/eval1 goldens docs/dev/eval1/scifact_meta.json work/tables.md
python3 tools/eval1/flops.py
```

Files in `docs/dev/eval1/`: `<set>_<model>.jsonl` (one line per pair with `key`, `score`, `n_tokens`, `truncated`;
sets `g40`, `g120`, `scifact_sub100`; models `qwen06`, `qwen4b`, `bge`, `gte`, `mxbai`), `scifact_meta.json`
(relevance judgements, BM25 top 100, the query subset and order), `scifact_sub100_qids.txt` and `params.json`.
`analyze.py` over these files reproduces every table on this page. The Qwen3-Reranker-4B SciFact run was interrupted
by a time limit after 1,176 pairs and finished with `tools/eval1/resume4b.sh`. Scoring is per pair and resumable, so
the scores are those of an uninterrupted run.

