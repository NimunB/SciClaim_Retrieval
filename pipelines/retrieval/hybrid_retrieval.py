import os
import sys
import json
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import (
    CORPUS_PATH,
    PROCESSED_DATA_PATH,
    SCIFACT_URL,
    SCIFACT_DIR,
    BM25_INDEX_DIR,
    BM25_COLLECTION_DIR,
    BM25_COLLECTION_FILE,
    DENSE_INDEX_DIR,
    DENSE_INDEX_FILE,
    DENSE_DOC_IDS_FILE,
    DENSE_MODEL_NAME,
)

from data.preprocess import preprocess_corpus, download_scifact
from retrieval.bm25_retriever import build_bm25_collection, build_bm25_index
from retrieval.dense_retriever import build_dense_index
from retrieval.hybrid_retriever import hybrid_retrieve
from evaluation.evaluate import evaluate_retrieval_results


def prepare_pipeline():
    # Step 1 — ensure SciFact is downloaded
    if not os.path.exists(CORPUS_PATH):
        print(f"[1/5] Downloading SciFact at {CORPUS_PATH}.")
        try:
            download_scifact()
        except Exception as e:
            print(f"\n[ERROR] Could not download SciFact: {e}")
            print("Download manually from:")
            print(f"  {SCIFACT_URL}")
            print(f"and unzip into: {os.path.dirname(SCIFACT_DIR)}")
            sys.exit(1)
    else:
        print("[1/5] SciFact corpus already exists, skipping.")

    # Step 2 — preprocess
    if not os.path.exists(PROCESSED_DATA_PATH):
        print("[2/5] Preprocessing corpus...")
        preprocess_corpus(CORPUS_PATH, PROCESSED_DATA_PATH)
        print("     Done.")
    else:
        print("[2/5] Preprocessed corpus already exists, skipping.")

    # Step 3 — build BM25 collection + index
    if not os.path.exists(BM25_COLLECTION_FILE):
        print("[3/5] Building BM25 collection...")
        build_bm25_collection(PROCESSED_DATA_PATH, BM25_COLLECTION_FILE)
        print("     Done.")
    else:
        print("[3/5] BM25 collection already exists, skipping.")

    if not os.path.exists(BM25_INDEX_DIR):
        print("      Building BM25 index (this takes ~10s)...")
        try:
            build_bm25_index(BM25_COLLECTION_DIR, BM25_INDEX_DIR)
            print("     Done.")
        except RuntimeError as e:
            print(f"\n[ERROR] {e}")
            print("\nMake sure you have:")
            print("  1. Java 21 installed")
            print("  2. Your venv activated")
            print("  3. pyserini installed in your venv")
            sys.exit(1)
    else:
        print("      BM25 index already exists, skipping.")

    # Step 4 — build dense index
    if not os.path.exists(DENSE_INDEX_FILE) or not os.path.exists(DENSE_DOC_IDS_FILE):
        print("[4/5] Building dense index...")
        try:
            os.makedirs(DENSE_INDEX_DIR, exist_ok=True)
            build_dense_index(
                prepared_path=PROCESSED_DATA_PATH,
                index_path=DENSE_INDEX_FILE,
                doc_ids_path=DENSE_DOC_IDS_FILE,
                model_name=DENSE_MODEL_NAME,
                batch_size=64,
            )
            print("     Done.")
        except Exception as e:
            print(f"\n[ERROR] Could not build dense index: {e}")
            print("\nMake sure you have:")
            print("  1. Your venv activated")
            print("  2. sentence-transformers installed")
            print("  3. faiss-cpu installed")
            sys.exit(1)
    else:
        print("[4/5] Dense index already exists, skipping.")


def load_query_texts(queries_path: str) -> dict:
    query_texts = {}
    with open(queries_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            query_texts[str(row["_id"])] = row["text"]
    return query_texts


def load_query_ids_from_qrels(qrels_path: str) -> list:
    query_ids = set()
    with open(qrels_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            query_ids.add(str(row["query-id"]))
    return sorted(query_ids, key=int)


def run_pipeline(query: str):
    prepare_pipeline()

    # Step 5 — hybrid retrieve
    print(f"\n[5/5] Running hybrid query: '{query}'")
    results = hybrid_retrieve(
        query=query,
        bm25_index_dir=BM25_INDEX_DIR,
        dense_index_path=DENSE_INDEX_FILE,
        dense_doc_ids_path=DENSE_DOC_IDS_FILE,
        prepared_path=PROCESSED_DATA_PATH,
        model_name=DENSE_MODEL_NAME,
        k=20,
        k_bm25=20,
        k_dense=20,
        alpha=0.5,
    )
    return results


if __name__ == "__main__":
    split = "test"
    run_all_queries = True

    if run_all_queries:
        prepare_pipeline()

        qrels_path = os.path.join(SCIFACT_DIR, "qrels", f"{split}.tsv")
        queries_path = os.path.join(SCIFACT_DIR, "queries.jsonl")
        query_texts = load_query_texts(queries_path)
        query_ids = load_query_ids_from_qrels(qrels_path)

        all_metrics = []
        total_queries = len(query_ids)
        for index, query_id in enumerate(query_ids, start=1):
            query = query_texts.get(query_id)
            if query is None:
                print(f"\n[WARN] Missing query text for query_id={query_id}; skipping.")
                continue

            print(f"Processing query {index}/{total_queries}: query_id={query_id}")
            results = hybrid_retrieve(
                query=query,
                bm25_index_dir=BM25_INDEX_DIR,
                dense_index_path=DENSE_INDEX_FILE,
                dense_doc_ids_path=DENSE_DOC_IDS_FILE,
                prepared_path=PROCESSED_DATA_PATH,
                model_name=DENSE_MODEL_NAME,
                k=20,
                k_bm25=20,
                k_dense=20,
                alpha=0.5,
            )
            metrics = evaluate_retrieval_results(
                results,
                query_id=query_id,
                split=split,
                pipelineStage="retrieval",
                verbose=False,
            )
            all_metrics.append(metrics)

        if all_metrics:
            metric_names = all_metrics[0].keys()
            print(f"\nMacro-average over {len(all_metrics)} queries:")
            for name in metric_names:
                average_value = sum(metric[name] for metric in all_metrics) / len(all_metrics)
                print(f"{name}: {average_value:.4f}")
    else: # Custom query
        query = "vitamin D colorectal cancer"
        print(f"Using custom query: {query}")
        results = run_pipeline(query)
        print("\nTop hybrid results:\n")
        for i, r in enumerate(results, 1):
            print(f"Rank {i}")
            print(f"Doc ID      : {r['doc_id']}")
            print(f"Final Score : {r['score']:.4f}")
            print(f"BM25 Score  : {r['bm25_score']:.4f}")
            print(f"Dense Score : {r['dense_score']:.4f}")
            if r.get("title"):
                print(f"Title       : {r['title']}")
            if r.get("snippet"):
                print(f"Abstract    : {r['snippet']}...")
            print("-" * 100)

# RESULTS FOR TEST:
# Macro-average over 300 queries:
# Recall@1: 0.5757
# nDCG@1: 0.5967
# Recall@3: 0.7299
# nDCG@3: 0.6783
# Recall@5: 0.7787
# nDCG@5: 0.6987