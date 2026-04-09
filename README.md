# SciClaim Retrieval

SciFact retrieval system with BM25, dense retrieval, and hybrid retrieval pipelines.

## Setup

### 1. Install Java (required for Pyserini / Lucene)

Mac:

```bash
brew install openjdk@21
```

Ubuntu / Colab:

```bash
sudo apt-get install openjdk-21-jdk
```

Windows:

Download from https://adoptium.net

### 2. Create and activate virtual environment

```bash
python -m venv venv
```

Mac/Linux:

```bash
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

# Pipelines

### Run Modes

All retrieval pipelines support two run modes in their main block:

1. Custom single query mode
- Set `run_all_queries = False`
- Uses hardcoded query: `"vitamin D colorectal cancer"`
- Verbose output by default

2. All test queries mode
- Set `run_all_queries = True`
- Uses all query IDs from `data/scifact/qrels/test.tsv`
- Non-verbose per-query evaluation by default
- Prints macro-average metrics at the end

# Retrieval

### Pipelines

To run and replicate results:

```bash
python pipelines/retrieval/bm25_retrieval.py
python pipelines/retrieval/dense_retrieval.py
python pipelines/retrieval/hybrid_retrieval.py
```

- `bm25_retrieval.py`
- `dense_retrieval.py` — Dense transformer model: sentence-transformers/all-MiniLM-L6-v2
- `hybrid_retrieval.py` — Fusion weight alpha = 0.5: final_score = alpha * bm25_norm + (1 - alpha) * dense_norm.

### Evaluation Metrics

- Retrieval evaluates Recall and nDCG at @1, @3, @5.
- Why: retrieval pipelines return top 20 documents per query, so @5 is still a meaningful early-precision cutoff.

### Retrieval Output Size

- For each query, BM25/Dense/Hybrid retrieval returns top 20 candidate documents.

### Results

Test set size: 300 queries.

Chart:

| Model  | Recall@1 | Recall@3 | Recall@5 | nDCG@1 | nDCG@3 | nDCG@5 |
|--------|----------|----------|----------|--------|--------|--------|
| BM25   | 0.5371   | 0.7059   | 0.7426   | 0.5533 | 0.6432 | 0.6573 |
| Dense  | 0.4890   | 0.6587   | 0.7313   | 0.5100 | 0.5993 | 0.6298 |
| Hybrid | 0.5757   | 0.7299   | 0.7787   | 0.5967 | 0.6783 | 0.6987 |

Graph 1 (Recall across retrieval methods):

![Recall Across Dense, BM25, Hybrid](pipelines/retrieval/results/retrieval_recall.png)

Graph 2 (nDCG across retrieval methods):

![nDCG Across Dense, BM25, Hybrid](pipelines/retrieval/results/retrieval_ndcg.png)

To regenerate the figures:

```bash
python pipelines/retrieval/results/plot_results.py
```

Hybrid outperforms BM25, and BM25 outperforms Dense across all reported retrieval metrics.

# Rewriting

### Pipelines

Rewrite model: Qwen/Qwen3-1.7B

To run and replicate results:

```bash
python pipelines/rewriting/bm25_rewriting.py
python pipelines/rewriting/dense_rewriting.py
python pipelines/rewriting/hybrid_rewriting.py
```

- `bm25_rewriting.py` — rewrites claim to a BM25-friendly sparse query
- `dense_rewriting.py` — rewrites claim to a dense-friendly semantic query
- `hybrid_rewriting.py` — rewrites claim to both and fuses BM25 + dense scores

### Authentication (Required For Qwen)

Before running rewriting pipelines, export your Hugging Face token in the terminal session:

```bash
export HF_TOKEN=<your_huggingface_token>
```

Then run the pipeline from the same terminal.

Security note: do not commit a real token value to source files or notebooks.

### Evaluation Metrics

- Rewriting pipelines evaluate Recall and nDCG at @1, @3, @5 (same as retrieval).

### Results

Test set size: 300 queries.

Chart:

| Model            | Recall@1 | Recall@3 | Recall@5 | nDCG@1 | nDCG@3 | nDCG@5 |
|------------------|----------|----------|----------|--------|--------|--------|
| BM25 Rewriting   | 0.5382   | 0.6984   | 0.7426   | 0.5600 | 0.6403 | 0.6586 |
| Dense Rewriting  | 0.5040   | 0.6514   | 0.7234   | 0.5233 | 0.6000 | 0.6293 |
| Hybrid Rewriting | 0.5832   | 0.7433   | 0.7814   | 0.6067 | 0.6913 | 0.7070 |

Dotted lines show the corresponding retrieval baseline (no rewriting) for each method.

Graph 1 (Recall across rewriting methods):

![Recall: Rewriting vs Retrieval Baseline](pipelines/rewriting/results/rewriting_recall.png)

Graph 2 (nDCG across rewriting methods):

![nDCG: Rewriting vs Retrieval Baseline](pipelines/rewriting/results/rewriting_ndcg.png)

To regenerate the figures:

```bash
python pipelines/rewriting/results/plot_results.py
```

Hybrid rewriting outperforms BM25 rewriting across all metrics. Both rewriting pipelines outperform their corresponding retrieval-only baselines.

# Reranking

Given the Hybrid + Rewriting experiments show the strongest Recall and nDCG results, that is the retrieval mechanism we will use. We will take the 20 results returned by this stage, and feed it into the cross-encoder to rerank, and return the top 3.

### Pipelines

To run and replicate results:

```bash
python pipelines/reranking/hybrid_rewriting_reranking.py
```

- `hybrid_rewriting_reranking.py` — hybrid rewriting retrieval followed by cross-encoder reranking

### How Reranking Works

The cross-encoder model (`cross-encoder/ms-marco-MiniLM-L-6-v2`) takes each `(claim, document)` pair as a single concatenated input and outputs a relevance score. Unlike the bi-encoders used in dense retrieval (which encode query and document separately), the cross-encoder attends to both at once, capturing fine-grained token-level interactions. This makes it significantly more accurate at judging relevance but too slow to run over the full corpus — so it only re-scores the 20 candidates already returned by hybrid rewriting retrieval, then returns the top 3.

### Evaluation Metrics

- Recall@1, Recall@2, Recall@3
- nDCG@1, nDCG@2, nDCG@3
- Why this is different from retrieval: reranking is a second-stage precision step on a short list, so @5 is not appropriate when only top 3 are produced.

### Reranking Output Size

- For each query, reranking returns top 3 documents.

### Results

Test set size: 300 queries.

Chart:

| Model            | Recall@1 | Recall@2 | Recall@3 | nDCG@1 | nDCG@2 | nDCG@3 |
|------------------|----------|----------|----------|--------|--------|--------|
| Hybrid Reranking | 0.5519   | 0.6432   | 0.6977   | 0.5767 | 0.6233 | 0.6471 |

Dotted line shows Hybrid Rewriting baseline (no reranking) at @1 and @3.

Graph 1 (Recall: Hybrid Rewriting vs Hybrid Rewriting + Reranking):

![Recall: Hybrid Rewriting vs Hybrid Rewriting + Reranking](pipelines/reranking/results/reranking_recall.png)

Graph 2 (nDCG: Hybrid Rewriting vs Hybrid Rewriting + Reranking):

![nDCG: Hybrid Rewriting vs Hybrid Rewriting + Reranking](pipelines/reranking/results/reranking_ndcg.png)

To regenerate the figures:

```bash
python pipelines/reranking/results/plot_results.py
```

Reranking improves precision at the top positions — nDCG@1 drops slightly vs the full retrieval list, as the cross-encoder re-orders a short 3-document output rather than a ranked 20-document list.

# Generation

### Pipeline

To run generation with hybrid generation + rewriting + reranking:

```bash
python pipelines/generation/hybrid_rewriting_generation.py
```

Key files:

- `pipelines/generation/hybrid_rewriting_generation.py` — end-to-end orchestration
- `generation/generator.py` — prompt construction, LLM inference, structured verdict parsing

### How Generation Works

Generation is the final stage after rewriting, retrieval, and reranking:

1. Rewrite each claim into:
- sparse query (BM25-friendly)
- dense query (semantic retrieval)

2. Retrieve candidates with hybrid search:
- BM25 + dense retrieval are fused (top-20 candidates)

3. Rerank with cross-encoder:
- reranker re-scores top candidates and keeps top-3 documents

4. Generate structured fact-check output:
- Prompt includes the original claim and top-3 evidence passages
- Model is instructed to output:
	- `Verdict: SUPPORTS / REFUTES / NOT ENOUGH INFO`
	- `Evidence Summary`
	- `Reasoning`
	- `Counter Evidence`

5. Parse model output:
- Verdict is extracted and normalized to one of:
	- `SUPPORTS`
	- `REFUTES`
	- `NOT_ENOUGH_INFO`
	- `UNKNOWN` (parse failure)

### Generation Model Choices

Generation currently supports two instruction-tuned causal LMs:

- Default: `Qwen/Qwen2.5-3B-Instruct`
- Alternative: `meta-llama/Llama-3.2-3B-Instruct`

The default is defined in `generation/generator.py` and can be overridden at runtime with the `GENERATOR_MODEL_NAME` environment variable.

Examples:

```bash
# Use default (Qwen)
python pipelines/generation/hybrid_rewriting_generation.py

# Force Llama for this run
GENERATOR_MODEL_NAME=meta-llama/Llama-3.2-3B-Instruct python pipelines/generation/hybrid_rewriting_generation.py
```

### Evaluation Sample Size

Generation runs on a random sample of **50 queries** from the 300-query test set (seed 42), as full-set inference is prohibitively slow on CPU.

### How Generation Evaluation Works (Accuracy + Latency)

Generation evaluation in all-test mode (`run_all_queries = True`) reports:

1. Verdict accuracy:
- Overall accuracy across evaluated test queries
- Per-class accuracy and class-wise counts
- Labels compared are `SUPPORTS`, `REFUTES`, `NOT_ENOUGH_INFO`

2. Parse diagnostics:
- `parse_failure_count` = number of predictions parsed as `UNKNOWN`
- `parse_failure_rate` over evaluated queries

3. End-to-end latency:
- Per-query timing from start of retrieval to end of generation
- Reports mean end-to-end latency (seconds)

### Results

Generator model: `Qwen/Qwen2.5-3B-Instruct` | Rewrite model: `Qwen/Qwen3-1.7B`

Sample size: 50 queries (random sample, seed 42).

| Metric                | Value           |
|-----------------------|-----------------|
| Overall Accuracy      | 0.5800 (29/50)  |
| Mean Latency (s)      | 36.181          |
| Parse Failure Count   | 1               |
| Parse Failure Rate    | 0.0200 (1/50)   |
| Rewrite Success Count | 50              |
| Rewrite Fallback Count| 0               |

Per-class accuracy:

| Class           | Accuracy | Count  |
|-----------------|----------|--------|
| SUPPORTS        | 0.8182   | 18/22  |
| REFUTES         | 0.5556   | 5/9    |
| NOT_ENOUGH_INFO | 0.3158   | 6/19   |

Ground-truth verdicts are derived from SciFact query metadata in `data/scifact/queries.jsonl`:

- empty metadata -> `NOT_ENOUGH_INFO`
- `count(CONTRADICT) >= count(SUPPORT)` with evidence -> `REFUTES`
- `count(SUPPORT) > count(CONTRADICT)` -> `SUPPORTS`

# Notes

- The code automatically downloads SciFact data when missing.
- When we submit, we need to delete the contents of the data folder (but keep the folder itself) due to memory limits, and the fact our code will download it if it is missing.
- Always activate your virtual environment before running pipelines.
- Install dependencies each time you pull:
```bash
pip install -r requirements.txt
```

# Cleanup

Use this section after submission if you want to reclaim disk space from tools, dependencies, indexes, and cached models.

### 1. Remove project-generated retrieval artifacts

From repo root:

```bash
rm -rf data/bm25_index data/bm25_collection data/dense_index data/processed
```

### 2. Remove Python dependencies for this project

If you used a virtual environment in the repo:

```bash
rm -rf venv
```

Optional: clear pip download/build cache:

```bash
pip cache purge
```

### 3. Remove local LLM / embedding model caches

Many models are cached under Hugging Face and Torch cache folders.

Mac/Linux:

```bash
rm -rf ~/.cache/huggingface ~/.cache/torch
```

Windows (PowerShell):

```powershell
Remove-Item -Recurse -Force "$env:USERPROFILE\\.cache\\huggingface"
Remove-Item -Recurse -Force "$env:USERPROFILE\\.cache\\torch"
```

### 4. Optional: uninstall Java 21

Mac:

```bash
brew uninstall openjdk@21
```

Ubuntu / Colab:

```bash
sudo apt-get remove -y openjdk-21-jdk
sudo apt-get autoremove -y
```

Windows:

Control Panel -> Programs -> Uninstall a Program -> Java 21 -> Uninstall
