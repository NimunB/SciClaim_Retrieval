# TODO: DOES RTHIS NEED TO BE IN CONFIG: from config import BM25_K1, BM25_B

import json, os, subprocess, sys

def build_bm25_collection(prepared_path: str, collection_path: str):
    """Convert prepared JSONL → Pyserini JsonCollection format."""
    os.makedirs(os.path.dirname(collection_path), exist_ok=True)
    count = 0
    with open(prepared_path, "r", encoding="utf-8") as fin, \
         open(collection_path, "w", encoding="utf-8") as fout:
        for line in fin:
            d = json.loads(line)
            fout.write(json.dumps({"id": d["doc_id"], "contents": d["bm25_text"]},
                                  ensure_ascii=False) + "\n")
            count += 1
    print(f"Converted {count} docs → {collection_path}")

def build_bm25_index(collection_dir: str, index_dir: str, threads: int = 2):
    """Build Lucene BM25 index via Pyserini CLI."""
    # Use sys.executable so we always call the same Python that's running now
    result = subprocess.run(
        [
            sys.executable, "-m", "pyserini.index.lucene",
            "--collection", "JsonCollection",
            "--input", collection_dir,
            "--index", index_dir,
            "--generator", "DefaultLuceneDocumentGenerator",
            "--threads", str(threads),
            "--storePositions", "--storeDocvectors", "--storeRaw"
        ],
        capture_output=True,
        text=True
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"BM25 indexing failed:\n{result.stderr}"
        )
    print(result.stdout)

def bm25_retrieve(query: str, index_dir: str, k: int = 50, snippet_len: int = 220):
    """Return list of {doc_id, score} dicts."""
    try:
        from pyserini.search.lucene import LuceneSearcher
    except ImportError:
        raise ImportError("pyserini not installed. Run: pip install pyserini")

    if not os.path.exists(index_dir):
        raise FileNotFoundError(
            f"BM25 index not found at {index_dir}. Run pipeline to build it first."
        )

    searcher = LuceneSearcher(index_dir)
    hits = searcher.search(query, k=k)
    results = []
    for h in hits:
        raw = json.loads(searcher.doc(h.docid).raw())
        results.append({
            "doc_id":  h.docid,
            "score":   float(h.score),
            "snippet": raw.get("contents", "")[:snippet_len]
        })
    return results