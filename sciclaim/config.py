import os
import re
from pathlib import Path

# These two must be set before torch is imported anywhere in the process
# Lets unsupported Apple GPU operations fall back to CPU instead of crashing
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# Stops the tokenizer thread pool from clashing with other native thread pools
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Every path is anchored to the repo root, so commands work from any folder
REPO_ROOT = Path(__file__).resolve().parent.parent
# The data folder can be moved (for example onto a larger disk) with one variable
DATA_DIR = Path(os.getenv("SCICLAIM_DATA_DIR", REPO_ROOT / "data"))

# Raw SciFact download
SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SCIFACT_DIR = DATA_DIR / "scifact"
CORPUS_PATH = SCIFACT_DIR / "corpus.jsonl"
QUERIES_PATH = SCIFACT_DIR / "queries.jsonl"

# Expected SHA-256 of each downloaded file, so every machine works from identical data
SCIFACT_SHA256 = {
    "corpus.jsonl": "dec31c8182f3d744c7d2c09423756fd1d17cbef75808db13ba01cc0aab4d1ac6",
    "queries.jsonl": "8ff84a7c903f722981cd8d595c022660140c51867b27608a6d4910db86080313",
    "qrels/train.tsv": "a53f2114831916c096b6c37d9e54da68cef4efdcdbd5ed46533601af972acf1d",
    "qrels/test.tsv": "0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c",
}

# Files derived from the download (all rebuilt by `sciclaim index`)
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "corpus_preprocessed.jsonl"
BM25_COLLECTION_DIR = DATA_DIR / "bm25_collection"
BM25_COLLECTION_FILE = BM25_COLLECTION_DIR / "collection.jsonl"
BM25_INDEX_DIR = DATA_DIR / "bm25_index"
DENSE_INDEX_ROOT = DATA_DIR / "dense_index"

# Saved experiment runs are small and are committed to the repo
RESULTS_DIR = REPO_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
# Cached query rewrites, so each claim is only rewritten once per model and prompt
REWRITE_CACHE_DIR = DATA_DIR / "cache" / "rewrites"
# Locally trained models before they are uploaded
MODELS_DIR = REPO_ROOT / "models"

# The setup `sciclaim verify` and `sciclaim demo` use when no config file is named
DEFAULT_PIPELINE_CONFIG = REPO_ROOT / "configs" / "gen_default.toml"

# Default models; each can be swapped with an environment variable
DENSE_MODEL_NAME = os.getenv("DENSE_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL_NAME = os.getenv("RERANKER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2")
REWRITE_MODEL_NAME = os.getenv("REWRITE_MODEL_NAME", "Qwen/Qwen3-1.7B")
GENERATOR_MODEL_NAME = os.getenv("GENERATOR_MODEL_NAME", "Qwen/Qwen2.5-3B-Instruct")


# Path of the qrels (relevance labels) file for one split
def qrels_path(split: str) -> Path:
    return SCIFACT_DIR / "qrels" / f"{split}.tsv"


# Turn a model name or path into a safe folder name
def slugify(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", str(name)).strip("_")


# Each dense model gets its own index folder, so several encoders can coexist
def dense_index_dir(model_name: str) -> Path:
    return DENSE_INDEX_ROOT / slugify(model_name)


# Pick the best available device: NVIDIA GPU, then Apple GPU, then CPU
def get_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# Models trained here are referred to by a repo-relative path; make that work from any folder
def resolve_model(name: str) -> str:
    local = REPO_ROOT / name
    return str(local) if local.exists() else name


# A Hub model can be pinned to an exact version by writing "name@revision" in a config
def split_revision(name: str) -> tuple:
    repo, _, revision = str(name).partition("@")
    return repo, revision or None
