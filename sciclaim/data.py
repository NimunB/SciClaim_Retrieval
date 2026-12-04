import csv
import hashlib
import json
import random
import re
import urllib.request
import zipfile
from pathlib import Path

from sciclaim.config import DATA_DIR, SCIFACT_DIR, SCIFACT_SHA256, SCIFACT_URL


# Hash a file in chunks so large files never have to fit in memory
def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Fail loudly if any SciFact file differs from the version the results were computed on
def verify_scifact() -> None:
    for rel_path, expected in SCIFACT_SHA256.items():
        actual = sha256_of(SCIFACT_DIR / rel_path)
        if actual != expected:
            raise RuntimeError(f"Checksum mismatch for {rel_path}: expected {expected}, got {actual}")


# Download and unzip SciFact with the standard library (no wget needed), then verify it
def download_scifact() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "scifact.zip"
    print(f"Downloading SciFact from {SCIFACT_URL}")
    urllib.request.urlretrieve(SCIFACT_URL, zip_path)
    # The archive contains a top-level scifact/ folder, so extract next to it
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(DATA_DIR)
    zip_path.unlink()
    verify_scifact()
    print(f"SciFact ready at {SCIFACT_DIR}")


# Join title and abstract into one document string
def build_full_text(title: str, text: str) -> str:
    title = (title or "").strip()
    text = (text or "").strip()
    # Drop trailing punctuation from the title so we never produce ".."
    title = re.sub(r"[\.:\s]+$", "", title)
    if title and text:
        return f"{title}. {text}"
    return title or text


# Remove control characters and collapse whitespace, leaving the wording untouched
def make_raw_text(full_text: str) -> str:
    full_text = re.sub(r"[\u0000-\u001F\u007F]", " ", full_text)
    return re.sub(r"\s+", " ", full_text).strip()


# Light lexical normalisation for BM25: lowercase and unify dash variants
def make_bm25_text(raw_text: str) -> str:
    t = raw_text.lower()
    t = t.replace("–", "-").replace("—", "-").replace("−", "-")
    t = re.sub(r"[\u0000-\u001F\u007F]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# Dense encoders work best on natural text, so this is deliberately a no-op
def make_dense_text(raw_text: str) -> str:
    return raw_text


# Lowercase and tidy a query before BM25 search
def normalize_bm25_query(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


# Only strip control characters for dense search; wording and case are preserved
def normalize_dense_query(text: str) -> str:
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Read corpus.jsonl and write one record per document with every text variant
def preprocess_corpus(corpus_path: Path, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(corpus_path, "r", encoding="utf-8") as f, open(out_path, "w", encoding="utf-8") as out:
        for line in f:
            d = json.loads(line)
            raw_text = make_raw_text(build_full_text(d.get("title", ""), d.get("text", "")))
            rec = {
                "doc_id": str(d["_id"]),
                "title": d.get("title", ""),
                "abstract": d.get("text", ""),
                "raw_text": raw_text,
                "dense_text": make_dense_text(raw_text),
                "bm25_text": make_bm25_text(raw_text),
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    print(f"Wrote {count} documents to {out_path}")
    return count


# Load the prepared corpus once as doc_id -> record, for showing and reranking text
def load_corpus(prepared_path: Path) -> dict:
    corpus = {}
    with open(prepared_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            corpus[str(d["doc_id"])] = d
    return corpus


# Load every claim as query_id -> text
def load_queries(queries_path: Path) -> dict:
    queries = {}
    with open(queries_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[str(row["_id"])] = row["text"]
    return queries


# Load relevance labels once as query_id -> set of relevant doc_ids
def load_qrels(path: Path) -> dict:
    qrels = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            # Only positive scores count as relevant
            if float(row["score"]) > 0:
                qrels.setdefault(str(row["query-id"]), set()).add(str(row["corpus-id"]))
    return qrels


# Split the training claims into a part to fit on and a held-out part for making choices
def split_train_dev(train_qrels: dict, dev_fraction: float = 0.2, seed: int = 42) -> tuple:
    # Sort first so the shuffle starts from the same order on every machine
    query_ids = sorted(train_qrels, key=int)
    random.Random(seed).shuffle(query_ids)
    cut = int((1 - dev_fraction) * len(query_ids))
    return sorted(query_ids[:cut], key=int), sorted(query_ids[cut:], key=int)


# Query ids for a named split: test, train (all), fit (training part) or dev (held-out part)
def query_ids_for_split(split: str) -> tuple:
    from sciclaim.config import qrels_path

    if split == "test":
        qrels = load_qrels(qrels_path("test"))
        return sorted(qrels, key=int), qrels
    qrels = load_qrels(qrels_path("train"))
    if split == "train":
        return sorted(qrels, key=int), qrels
    fit_ids, dev_ids = split_train_dev(qrels)
    if split == "fit":
        return fit_ids, qrels
    if split == "dev":
        return dev_ids, qrels
    raise ValueError("split must be 'test', 'train', 'fit' or 'dev'")
