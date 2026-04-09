import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import DENSE_DOC_IDS_FILE, DENSE_INDEX_FILE, DENSE_MODEL_NAME, PROCESSED_DATA_PATH, SCIFACT_DIR
from data.preprocess import load_query_ids_from_qrels, load_query_texts
from evaluation.evaluate import evaluate_retrieval_results
from pipelines.rewriting.hybrid_rewriting import prepare_pipeline, run_pipeline
from rewriting.reformulator import REWRITE_MODEL_NAME, load_rewrite_model


if __name__ == "__main__":
    split = "test"
    run_all_queries = False

    prepare_pipeline()

    print(f"\nLoading rewrite model: {REWRITE_MODEL_NAME}")
    tokenizer_rw, model_rw = load_rewrite_model(REWRITE_MODEL_NAME)

    # Lazy imports: sentence_transformers must load after Qwen3 to avoid segfault on Python 3.13
    from retrieval.dense_retriever import DenseRetriever
    from reranking.reranker import RERANKER_MODEL_NAME, load_doc_text_lookup, load_reranker, rerank

    print(f"Loading reranker: {RERANKER_MODEL_NAME}")
    reranker = load_reranker()

    dense_retriever = DenseRetriever(
        index_path=DENSE_INDEX_FILE,
        doc_ids_path=DENSE_DOC_IDS_FILE,
        prepared_path=PROCESSED_DATA_PATH,
        model_name=DENSE_MODEL_NAME,
    )

    print(f"Loading doc text lookup from {PROCESSED_DATA_PATH}")
    doc_text_lookup = load_doc_text_lookup(PROCESSED_DATA_PATH)
    print(f"Loaded reranking texts: {len(doc_text_lookup)}")

    if run_all_queries:
        qrels_path = os.path.join(SCIFACT_DIR, "qrels", f"{split}.tsv")
        queries_path = os.path.join(SCIFACT_DIR, "queries.jsonl")

        query_texts = load_query_texts(queries_path)
        query_ids = load_query_ids_from_qrels(qrels_path)

        all_metrics = []
        rewrite_success_count = 0
        rewrite_fallback_count = 0
        total_queries = len(query_ids)

        for index, query_id in enumerate(query_ids, start=1):
            claim = query_texts.get(query_id)
            if claim is None:
                print(f"\n[WARN] Missing query text for query_id={query_id}; skipping.")
                continue

            print(f"Processing query {index}/{total_queries}: query_id={query_id}")
            rewrite_info, hybrid_results = run_pipeline(claim, tokenizer_rw, model_rw, dense_retriever, k=20, alpha=0.5)

            if rewrite_info.get("rewrite_status") == "success":
                rewrite_success_count += 1
            else:
                rewrite_fallback_count += 1

            reranked_results = rerank(
                query=claim,
                hybrid_results=hybrid_results,
                doc_text_lookup=doc_text_lookup,
                reranker=reranker,
                top_n=20,
            )[:3]

            metrics = evaluate_retrieval_results(
                reranked_results,
                query_id=query_id,
                split=split,
                pipelineStage="reranking",
                verbose=False,
            )
            all_metrics.append(metrics)

        if all_metrics:
            metric_names = all_metrics[0].keys()
            print(f"\nMacro-average over {len(all_metrics)} queries:")
            for name in metric_names:
                average_value = sum(metric[name] for metric in all_metrics) / len(all_metrics)
                print(f"{name}: {average_value:.4f}")

            total_rewrites = rewrite_success_count + rewrite_fallback_count
            if total_rewrites > 0:
                print("\nRewriting diagnostics:")
                print(f"rewrite_success_count: {rewrite_success_count}")
                print(f"rewrite_fallback_count: {rewrite_fallback_count}")
    else:
        claim = "Vitamin D reduces the risk of influenza."
        rewrite_info, hybrid_results = run_pipeline(claim, tokenizer_rw, model_rw, dense_retriever, k=20, alpha=0.5)

        reranked_results = rerank(
            query=claim,
            hybrid_results=hybrid_results,
            doc_text_lookup=doc_text_lookup,
            reranker=reranker,
            top_n=20,
        )[:3]

        print("\nOriginal claim:")
        print(rewrite_info["claim"])
        print("\nSparse rewritten query:")
        print(rewrite_info["sparse_query"])
        print("\nDense rewritten query:")
        print(rewrite_info["dense_query"])

        print("\nTop reranked results:\n")
        for rank, row in enumerate(reranked_results[:3], start=1):
            print(f"Rank {rank}")
            print(f"Doc ID         : {row['doc_id']}")
            print(f"Cross Score    : {row['cross_score']:.4f}")
            print(f"Hybrid Score   : {row['score']:.4f}")
            print(f"BM25 Score     : {row['bm25_score']:.4f}")
            print(f"Dense Score    : {row['dense_score']:.4f}")
            print("-" * 80)

# RESULTS FOR TEST:
# Macro-average over 300 queries:
# Recall@1: 0.5519
# nDCG@1: 0.5767
# Recall@2: 0.6432
# nDCG@2: 0.6233
# Recall@3: 0.6977
# nDCG@3: 0.6471