import os, sys
from config import (
    CORPUS_PATH, PROCESSED_DATA_PATH, BM25_INDEX_DIR, BM25_COLLECTION_DIR, BM25_COLLECTION_FILE,
    SCIFACT_URL, SCIFACT_DIR
)
from data.preprocess import preprocess_corpus, download_scifact
from retrieval.bm25_retriever import build_bm25_collection, build_bm25_index, bm25_retrieve

def run_pipeline(query: str):
    # Step 1 — ensure SciFact is downloaded
    if not os.path.exists(CORPUS_PATH):
        print(f"[1/4] Downloading SciFact at {CORPUS_PATH}.")
        try:
            download_scifact()
        except Exception as e:
            print(f"\n[ERROR] Could not download SciFact: {e}")
            print("Download manually from:")
            print(f"  {SCIFACT_URL}")
            print(f"and unzip into: {os.path.dirname(SCIFACT_DIR)}")
            sys.exit(1)
    else:
        print("[1/4] SciFact corpus already exists, skipping.")

    # Step 2 — preprocess
    if not os.path.exists(PROCESSED_DATA_PATH):
        print(f"[2/4] Preprocessing corpus...")
        preprocess_corpus(CORPUS_PATH, PROCESSED_DATA_PATH)
        print("     Done.")
    else:
        print("[2/4] Preprocessed corpus already exists, skipping.")

    # Step 3 — build collection
    if not os.path.exists(BM25_COLLECTION_FILE):
        print("[3/4] Building BM25 collection...")
        build_bm25_collection(PROCESSED_DATA_PATH, BM25_COLLECTION_FILE)
        print("     Done.")
    else:
        print("[3/4] BM25 collection already exists, skipping.")

    # Step 4 — build BM25 index
    if not os.path.exists(BM25_INDEX_DIR):
        print("[4/4] Building BM25 index (this takes ~10s)...")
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
        print("[4/4] BM25 index already exists, skipping.")
    
    # Step 5 — retrieve (for testing)
    print(f"\nRunning query: '{query}'")
    results = bm25_retrieve(query, BM25_INDEX_DIR, k=20)
    return results

if __name__ == "__main__":
    results = run_pipeline("vitamin D colorectal cancer")
    for i, r in enumerate(results, 1):
        print(f"Rank {i} | docid={r['doc_id']} | score={r['score']:.4f}")
        print(f"Snippet: {r['snippet']}...\n")
