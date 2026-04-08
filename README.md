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

## Retrieval Pipelines

Pipelines are in:

- pipelines/retrieval/bm25_retrieval.py
- pipelines/retrieval/dense_retrieval.py
- pipelines/retrieval/hybrid_retrieval.py

Run any pipeline with:

```bash
python pipelines/retrieval/<pipeline_file>.py
```

Example:

```bash
python pipelines/retrieval/hybrid_retrieval.py
```

## Two Run Modes (Current Structure)

Each retrieval pipeline supports exactly 2 options in its main block:

1. Custom single query mode
- Controlled by `run_all_queries = False`
- Uses hardcoded custom query: `"vitamin D colorectal cancer"`
- Verbose output (top ranked documents printed)

2. All test queries mode
- Controlled by `run_all_queries = True`
- Loads all query IDs from `data/scifact/qrels/test.tsv`
- Runs retrieval for each test query
- Quiet per-query evaluation
- Prints only final macro-average metrics

## Retrieval Evaluation Metrics

For retrieval evaluation, we report:

- Recall@1, Recall@3, Recall@5
- nDCG@1, nDCG@3, nDCG@5

Single-query evaluation is implemented in evaluation/evaluate.py.

## Retrieval Results (Test Set)

These are the macro-averages currently recorded at the end of each retrieval pipeline file.

### BM25 (300 test queries)

- Recall@1: 0.5371
- nDCG@1: 0.5533
- Recall@3: 0.7059
- nDCG@3: 0.6432
- Recall@5: 0.7426
- nDCG@5: 0.6573

### Dense (300 test queries)

- Recall@1: 0.4890
- nDCG@1: 0.5100
- Recall@3: 0.6587
- nDCG@3: 0.5993
- Recall@5: 0.7313
- nDCG@5: 0.6298

### Hybrid (300 test queries)

- Recall@1: 0.5757
- nDCG@1: 0.5967
- Recall@3: 0.7299
- nDCG@3: 0.6783
- Recall@5: 0.7787
- nDCG@5: 0.6987

## Notes

- The code automatically downloads SciFact data when missing.
- Before submission, remove large generated files inside data if needed for size limits.
- Always activate your virtual environment before running pipelines.

## Optional Cleanup: Uninstall Java 21 After Submission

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