# Try BM25's two parameters on held-out training claims, never on the test set.
# Usage:  uv run python scripts/tune_bm25.py
import json

from sciclaim import config
from sciclaim.data import load_queries, normalize_bm25_query, query_ids_for_split
from sciclaim.evaluation import evaluate_ranking, macro_average
from sciclaim.pipeline import prepare_data, prepare_indexes
from sciclaim.retrieval.bm25 import BM25Retriever

# k1 controls how much repeated words count; b controls how much long documents are penalised
K1_VALUES = [0.6, 0.9, 1.2, 1.5, 2.0]
B_VALUES = [0.2, 0.4, 0.6, 0.75, 0.9]


def main() -> None:
    prepare_data()
    prepare_indexes()
    queries = load_queries(config.QUERIES_PATH)
    dev_ids, qrels = query_ids_for_split("dev")
    searcher = BM25Retriever().searcher

    results = {}
    for k1 in K1_VALUES:
        for b in B_VALUES:
            searcher.set_bm25(k1, b)
            per_query = []
            for qid in dev_ids:
                hits = searcher.search(normalize_bm25_query(queries[qid]), k=20)
                per_query.append(evaluate_ranking([str(h.docid) for h in hits], qrels[qid]))
            results[f"k1={k1} b={b}"] = macro_average(per_query)

    print(f"BM25 parameters on {len(dev_ids)} held-out training claims (Pyserini's default is k1=0.9 b=0.4):")
    for name, m in sorted(results.items(), key=lambda kv: -kv[1]["nDCG@10"]):
        print(f"  {name:<16} nDCG@10 {m['nDCG@10']:.4f}   Recall@20 {m['Recall@20']:.4f}")

    out_dir = config.RESULTS_DIR / "tuning"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "bm25.json"
    out_path.write_text(json.dumps({"split": "dev", "n_queries": len(dev_ids), "default": "k1=0.9 b=0.4", "results": results}, indent=2) + "\n")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
