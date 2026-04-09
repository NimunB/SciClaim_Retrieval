import os

# Must be set before torch is imported anywhere in the process.
# Allows unsupported MPS ops to fall back to CPU instead of segfaulting.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# safetensors uses a Rust/Rayon thread pool for parallel loading which
# segfaults on Python 3.13. Force single-threaded loading.
os.environ.setdefault("RAYON_NUM_THREADS", "1")
# HuggingFace fast tokenizers spawn a Rust thread pool; combined with
# safetensors' Rayon pool this crashes on Python 3.13.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def get_device() -> str:
    """Return the best available device: cuda > mps > cpu."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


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