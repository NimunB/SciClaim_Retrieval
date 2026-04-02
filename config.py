import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(BASE_DIR, "data/scifact/corpus.jsonl")
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data/processed/corpus_preprocessed.jsonl")
BM25_COLLECTION_DIR = os.path.join(BASE_DIR, "data/bm25_collection")
BM25_COLLECTION_FILE = os.path.join(BM25_COLLECTION_DIR, "collection.jsonl")
BM25_INDEX_DIR = os.path.join(BASE_DIR, "data/bm25_index")
SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SCIFACT_DIR = os.path.join(BASE_DIR, "data/scifact")


# Model Names
DENSE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DENSE_INDEX_DIR = os.path.join("data", "dense_index")
DENSE_INDEX_FILE = os.path.join(DENSE_INDEX_DIR, "scifact_dense.faiss")
DENSE_DOC_IDS_FILE = os.path.join(DENSE_INDEX_DIR, "doc_ids.pkl")
# DENSE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# GENERATOR_MODEL_NAME = "meta-llama/Llama-2-7b-chat-hf"