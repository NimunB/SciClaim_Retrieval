import os, sys
from config import (
    CORPUS_PATH, PROCESSED_DATA_PATH, BM25_INDEX_DIR, BM25_COLLECTION_DIR, BM25_COLLECTION_FILE
)
from data.preprocess import preprocess_corpus
from retrieval.bm25_retriever import build_bm25_collection, build_bm25_index

def run_pipeline(query: str = "lalala"):
    # Step 1 — preprocess
    if not os.path.exists(PROCESSED_DATA_PATH):
        print(f"[1/3] Preprocessing corpus...")
        preprocess_corpus(CORPUS_PATH, PROCESSED_DATA_PATH)
        print("     Done.")
    else:
        print("[1/3] Preprocessed corpus already exists, skipping.")

    # Step 2 — build collection
    if not os.path.exists(BM25_COLLECTION_FILE):
        print("[2/3] Building BM25 collection...")
        build_bm25_collection(PROCESSED_DATA_PATH, BM25_COLLECTION_FILE)
        print("     Done.")
    else:
        print("[2/3] BM25 collection already exists, skipping.")

    # Step 3 — build index
    if not os.path.exists(BM25_INDEX_DIR):
        print("[3/3] Building BM25 index (this takes ~10s)...")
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
        print("[3/3] BM25 index already exists, skipping.")

    return PROCESSED_DATA_PATH

if __name__ == "__main__":
    # results = run_pipeline("Effect of vitamin D on COVID-19")
    # for r in results:
    #     print(f"[{r['score']:.4f}] {r['doc_id']}  {r.get('title', '')[:80]}")
    path = run_pipeline()
    print(f"Processed file saved at: {path}")