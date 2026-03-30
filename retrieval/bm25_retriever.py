# TODO: DOES RTHIS NEED TO BE IN CONFIG: from config import BM25_K1, BM25_B

import json, os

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
    os.system(
        f"python -m pyserini.index.lucene "
        f"--collection JsonCollection "
        f"--input {collection_dir} "
        f"--index {index_dir} "
        f"--generator DefaultLuceneDocumentGenerator "
        f"--threads {threads} "
        f"--storePositions --storeDocvectors --storeRaw"
    )

def bm25_retrieve(query: str, index_dir: str, k: int = 100):
    """Return list of {doc_id, score} dicts."""
    from pyserini.search.lucene import LuceneSearcher
    searcher = LuceneSearcher(index_dir)
    hits = searcher.search(query, k=k)
    return [{"doc_id": h.docid, "score": float(h.score)} for h in hits]
