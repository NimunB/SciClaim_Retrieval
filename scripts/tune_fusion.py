# Choose the hybrid fusion setting on held-out training claims, never on the test set.
# Usage:  uv run python scripts/tune_fusion.py --dense-model sentence-transformers/all-mpnet-base-v2
import argparse
import json

from sciclaim import config
from sciclaim.data import load_queries, query_ids_for_split
from sciclaim.evaluation import evaluate_ranking, macro_average
from sciclaim.pipeline import prepare_data, prepare_indexes
from sciclaim.retrieval.bm25 import BM25Retriever
from sciclaim.retrieval.dense import DenseRetriever
from sciclaim.retrieval.hybrid import fuse_rrf, fuse_weighted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense-model", default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--k", type=int, default=20)
    args = parser.parse_args()

    prepare_data()
    prepare_indexes(args.dense_model)
    queries = load_queries(config.QUERIES_PATH)
    dev_ids, qrels = query_ids_for_split("dev")
    bm25, dense = BM25Retriever(), DenseRetriever(args.dense_model)

    # Retrieve once per claim; every fusion setting reuses the same two lists
    cached = {qid: (bm25.retrieve(queries[qid], k=args.k), dense.retrieve(queries[qid], k=args.k)) for qid in dev_ids}

    # Score one way of fusing the two lists over all held-out claims
    def score(fuse) -> dict:
        per_query = [evaluate_ranking([r["doc_id"] for r in fuse(*cached[qid])[: args.k]], qrels[qid]) for qid in dev_ids]
        return macro_average(per_query)

    results = {"rrf": score(fuse_rrf)}
    for step in range(11):
        alpha = step / 10
        results[f"weighted alpha={alpha:.1f}"] = score(lambda b, d, a=alpha: fuse_weighted(b, d, a))

    print(f"Fusion settings on {len(dev_ids)} held-out training claims ({args.dense_model}):")
    for name, m in sorted(results.items(), key=lambda kv: -kv[1]["nDCG@10"]):
        print(f"  {name:<22} nDCG@10 {m['nDCG@10']:.4f}   Recall@20 {m['Recall@20']:.4f}   MRR {m['MRR']:.4f}")

    out_dir = config.RESULTS_DIR / "tuning"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"fusion__{config.slugify(args.dense_model)}.json"
    out_path.write_text(json.dumps({"dense_model": args.dense_model, "split": "dev", "n_queries": len(dev_ids), "results": results}, indent=2) + "\n")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
