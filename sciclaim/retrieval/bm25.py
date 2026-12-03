import json
import os
import subprocess
import sys
from pathlib import Path

from sciclaim.config import BM25_INDEX_DIR
from sciclaim.data import normalize_bm25_query


# Convert the prepared corpus into the {"id", "contents"} format Pyserini indexes
def build_bm25_collection(prepared_path: Path, collection_path: Path) -> None:
    collection_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(prepared_path, "r", encoding="utf-8") as fin, open(collection_path, "w", encoding="utf-8") as fout:
        for line in fin:
            d = json.loads(line)
            fout.write(json.dumps({"id": d["doc_id"], "contents": d["bm25_text"]}, ensure_ascii=False) + "\n")
            count += 1
    print(f"Converted {count} docs to {collection_path}")


# Build the Lucene index by calling Pyserini's indexer (needs Java 21)
def build_bm25_index(collection_dir: Path, index_dir: Path, threads: int = 2) -> None:
    # sys.executable guarantees the indexer runs in the same Python environment
    result = subprocess.run(
        [
            sys.executable, "-m", "pyserini.index.lucene",
            "--collection", "JsonCollection",
            "--input", str(collection_dir),
            "--index", str(index_dir),
            "--generator", "DefaultLuceneDocumentGenerator",
            "--threads", str(threads),
            "--storePositions", "--storeDocvectors", "--storeRaw",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"BM25 indexing failed (is Java 21 installed?):\n{result.stderr}")


# Sparse keyword retriever; opens the index once and reuses it for every query
class BM25Retriever:
    def __init__(self, index_dir: Path = BM25_INDEX_DIR):
        # Pyserini builds an OpenAI client on import, which fails without a key; no OpenAI call is ever made
        os.environ.setdefault("OPENAI_API_KEY", "unused")
        # Imported here because Pyserini starts a Java VM on import
        from pyserini.search.lucene import LuceneSearcher

        if not Path(index_dir).exists():
            raise FileNotFoundError(f"BM25 index not found at {index_dir}. Run `sciclaim index` first.")
        # Pyserini's default BM25 parameters (k1=0.9, b=0.4) are used unchanged
        self.searcher = LuceneSearcher(str(index_dir))

    # Return the top-k documents as [{doc_id, score}], best first
    def retrieve(self, query: str, k: int = 20) -> list:
        hits = self.searcher.search(normalize_bm25_query(query), k=k)
        return [{"doc_id": str(h.docid), "score": float(h.score)} for h in hits]
