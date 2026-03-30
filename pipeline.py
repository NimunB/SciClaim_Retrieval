import os
from config import (
    CORPUS_PATH, PROCESSED_DATA_PATH
)
from data.preprocess import preprocess_corpus

def run_pipeline(query: str = "lalala"):
    # Process data if not already done
    if not os.path.exists(PROCESSED_DATA_PATH):
        print(f"Starting preprocessing: {CORPUS_PATH} -> {PROCESSED_DATA_PATH}")
        preprocess_corpus(CORPUS_PATH, PROCESSED_DATA_PATH)
        print("Preprocessing complete.")

    return PROCESSED_DATA_PATH

if __name__ == "__main__":
    # results = run_pipeline("Effect of vitamin D on COVID-19")
    # for r in results:
    #     print(f"[{r['score']:.4f}] {r['doc_id']}  {r.get('title', '')[:80]}")
    path = run_pipeline()
    print(f"Processed file saved at: {path}")