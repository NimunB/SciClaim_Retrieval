import os
import sys

from config import (
    CORPUS_PATH,
    PROCESSED_DATA_PATH,
    SCIFACT_URL,
    SCIFACT_DIR,
    DENSE_INDEX_DIR,
    DENSE_INDEX_FILE,
    DENSE_DOC_IDS_FILE,
    DENSE_MODEL_NAME,
)

from data.preprocess import preprocess_corpus, download_scifact
from retrieval.dense_retriever import build_dense_index, dense_retrieve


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
        print("[2/4] Preprocessing corpus...")
        preprocess_corpus(CORPUS_PATH, PROCESSED_DATA_PATH)
        print("     Done.")
    else:
        print("[2/4] Preprocessed corpus already exists, skipping.")

    # Step 3 — build dense index
    if not os.path.exists(DENSE_INDEX_FILE) or not os.path.exists(DENSE_DOC_IDS_FILE):
        print("[3/4] Building dense index...")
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
        print("[3/4] Dense index already exists, skipping.")

    # Step 4 — retrieve
    print(f"\nRunning query: '{query}'")
    results = dense_retrieve(
        query=query,
        index_path=DENSE_INDEX_FILE,
        doc_ids_path=DENSE_DOC_IDS_FILE,
        prepared_path=PROCESSED_DATA_PATH,
        model_name=DENSE_MODEL_NAME,
        k=20,
    )
    return results


if __name__ == "__main__":
    results = run_pipeline("vitamin D colorectal cancer")
    for i, r in enumerate(results, 1):
        print(f"Rank {i} | docid={r['doc_id']} | score={r['score']:.4f}")
        if r.get("title"):
            print(f"Title: {r['title']}")
        print(f"Snippet: {r['snippet']}...\n")