# SciClaim_Retrieval

## 1. Install Java (required for Pyserini/Lucene)

**Mac**

```bash
brew install openjdk@21
```

**Ubuntu/Colab**

```bash
sudo apt-get install openjdk-21-jdk
```

**Windows**

Download from https://adoptium.net

## 2. Create and activate venv

```bash
python -m venv venv
```

- Mac/Linux: `source venv/bin/activate`
- Windows: `venv\Scripts\activate`

## 3. Install everything

```bash
pip install -r requirements.txt
```

## 4. Run

```bash
python [YOUR PIPELINE NAME].py
```

- Currently we have retrieval with BM25 working with: `pipeline_bm25_retrieval.py`

## Notes

- When we submit, we need to delete the contents of the data folder (but keep the folder itself) due to memory limits, and the fact our code will download it if it is missing.
- Each time you want to run pipelines, you need to activate the venv:
  - Mac/Linux: `source venv/bin/activate`
  - Windows: `venv\Scripts\activate`

## Next Steps

- **A)** Dense Retrieval Indexing Done (store things in data folder).
  - Use Paras's Colab for dense indexing: https://colab.research.google.com/drive/1mgp6HFLu14Ed6lHMcNwXeaioZ1xlxad1?usp=sharing#scrollTo=YRUP1MQBUduW
- **B)** Dense Retrieval Pipeline working (make a new one called `pipeline_dense_retrieval`). 
  - Code in `/retrieval/dense_retriever.py`.
  - Use Paras's Colab for dense retrieval: https://colab.research.google.com/drive/1mgp6HFLu14Ed6lHMcNwXeaioZ1xlxad1?usp=sharing#scrollTo=YRUP1MQBUduW
- **C)** Hybrid Retrieval Pipeline working (make a new one called `pipeline_hybrid_retrieval`).
  - Depends on Dense working.
  - Code in in `/retrieval/hybrid.py`.
  - Use Paras's Colab for hybrid retrieval: https://colab.research.google.com/drive/1mgp6HFLu14Ed6lHMcNwXeaioZ1xlxad1?usp=sharing#scrollTo=YRUP1MQBUduW
- **D)** Cross-encoder reranker working → in `/reranking`.
  - Use BM25 retrieval if dense/hybrid not done (no dependencies on others' work).
  - Do work in a new pipeline file.
- **E)** Query Preprocessing → in `/query/reformulator`.
  - Can test with BM25 retrieval (no dependencies on others' work).
  - Do work in a new pipeline file.
- **F)** Generation working → in `/generation`.
  - Can test with BM25 retrieval (no dependencies on others' work).
  - Do work in a new pipeline file.
- **G)** Evaluation for Retrieval.
- **H)** Evaluation for Reranking.
- **I)** Evaluation for End-to-End.
- **J)** Retrieval Experiments.
  - How BM25 compares to Dense compares to hybrid.
  - Different kinds of dense (SciBERT, RoBERTa, look at the report for what we said).
  - Get metrics for just retrieval and end-to-end.
- **K)** Reranking Experiments.
  - See what we said in the report for what we would compare.
  - Get metrics for just retrieval and end-to-end.
- **I)** Based on experiments, make 1 final pipeline.

As we add functionality, we would need to update our requirements.txt for which transformers model we need, etc. ALL external dependencies we need to download go here. Paras and Laman were seeing some issues with transformers versions, so we need to touch base about which one works.

## Uninstall Java 21 after submission

Only run these once everything is turned in.

**Mac**

```bash
brew uninstall openjdk@21
```

**Ubuntu/Colab**

```bash
sudo apt-get remove -y openjdk-21-jdk
sudo apt-get autoremove -y   # cleans up leftover dependencies
```

**Windows**

Control Panel → Programs → Uninstall a Program → find Java 21 → Uninstall