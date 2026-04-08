import csv
import os
import re, json
import subprocess, zipfile

from config import (
    SCIFACT_DIR, SCIFACT_URL,
)

# Ensuring SciFact is downloaded and unzipped, with error handling for common issues.
def download_scifact():
    zip_path = os.path.join(os.path.dirname(SCIFACT_DIR), "scifact.zip")
    
    print(f"Downloading SciFact from {SCIFACT_URL}...")
    subprocess.run(["wget", "-q", "-O", zip_path, SCIFACT_URL], check=True)
    
    print("Unzipping...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(os.path.dirname(SCIFACT_DIR))
    
    os.remove(zip_path)  # clean up the zip
    print("Done.")

# Construct a unified document representation by combining the title and abstract.
def build_full_text(title: str, text: str) -> str:
    title = (title or "").strip()
    text  = (text or "").strip()
    # remove trailing punctuation from title
    title = re.sub(r"[\.:\s]+$", "", title)
    if title and text:
        return f"{title}. {text}"
    return title or text

# Remove control characters and normalize whitespace while preserving the original text.
def make_raw_text(full_text: str) -> str:
    # 1) remove control characters (safe cleanup)
    full_text = re.sub(r"[\u0000-\u001F\u007F]", " ", full_text)
    # 2) collapse whitespace
    full_text = re.sub(r"\s+", " ", full_text).strip()
    return full_text

# Requires heavy normalization (lowercasing, removing stop words, stemming) because it only looks for exact word matches.
def make_bm25_text(raw_text: str) -> str:
    # 1) lowercase
    t = raw_text.lower()
    # 2) normalize common dash variants to "-"
    t = t.replace("–", "-").replace("—", "-").replace("−", "-")
    # 3) remove control chars
    t = re.sub(r"[\u0000-\u001F\u007F]", " ", t)
    # 4) collapse whitespace
    t = re.sub(r"\s+", " ", t).strip()
    return t

# Dense models handle the raw text much better.
def make_dense_text(raw_text: str) -> str:
    return raw_text  # minimal preprocessing for transformers

# Main preprocessing function to read the original corpus and write out the prepared version.
def preprocess_corpus(corpus_path: str, out_path: str):
    """Read corpus.jsonl, write to PROCESSED_DATA_PATH with all text variants."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    count = 0
    with open(corpus_path, "r", encoding="utf-8") as f, \
         open(out_path, "w", encoding="utf-8") as out:
        for line in f:
            d = json.loads(line)

            full_text  = build_full_text(d.get("title", ""), d.get("text", ""))
            raw_text   = make_raw_text(full_text)
            rec = {
                "doc_id":     d["_id"],
                "title":      d.get("title", ""),
                "abstract":   d.get("text", ""),
                "raw_text":   raw_text,
                "dense_text": make_dense_text(raw_text),
                "bm25_text":  make_bm25_text(raw_text),
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    print(f"Wrote {count} documents to {out_path}")


def load_query_texts(queries_path: str) -> dict:
    query_texts = {}
    with open(queries_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            query_texts[str(row["_id"])] = row["text"]
    return query_texts


def load_query_ids_from_qrels(qrels_path: str) -> list:
    query_ids = set()
    with open(qrels_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            query_ids.add(str(row["query-id"]))
    return sorted(query_ids, key=int)