import gc
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import DENSE_DOC_IDS_FILE, DENSE_INDEX_FILE, DENSE_MODEL_NAME, PROCESSED_DATA_PATH, SCIFACT_DIR
from data.preprocess import load_query_ids_from_qrels, load_query_texts
from evaluation.evaluate import evaluate_verdict_accuracy
from generation.generator import GENERATOR_MODEL_NAME, generate_verdict, load_generator_model, load_gold_verdicts
from pipelines.rewriting.hybrid_rewriting import prepare_pipeline
from rewriting.reformulator import REWRITE_MODEL_NAME, load_rewrite_model


if __name__ == "__main__":
    split = "test"
    run_all_queries = False

    prepare_pipeline()

    queries_path = os.path.join(SCIFACT_DIR, "queries.jsonl")
    qrels_path = os.path.join(SCIFACT_DIR, "qrels", f"{split}.tsv")

    # --- Phase 1: Rewriting ---
    # Load rewrite model, generate dual queries for all claims, then free memory
    # before loading the generator to avoid two large LLMs on CPU at once.
    print(f"\nLoading rewrite model: {REWRITE_MODEL_NAME}")
    tokenizer_rw, model_rw = load_rewrite_model(REWRITE_MODEL_NAME)

    SAMPLE_SIZE = 50

    if run_all_queries:
        query_texts = load_query_texts(queries_path)
        all_query_ids = load_query_ids_from_qrels(qrels_path)
        random.seed(42)
        query_ids = random.sample(sorted(all_query_ids), min(SAMPLE_SIZE, len(all_query_ids)))
        total_queries = len(query_ids)

        print(f"\nRewriting {total_queries} queries (random sample of {SAMPLE_SIZE} from {len(all_query_ids)})...")
        rewrite_cache = {}  # query_id -> rewrite_info dict
        for index, query_id in enumerate(query_ids, start=1):
            claim = query_texts.get(query_id)
            if claim is None:
                print(f"[WARN] Missing query text for query_id={query_id}; skipping.")
                continue
            rewrite_cache[query_id] = {"claim": claim}

        # Actually run rewriting inline (run_pipeline does rewrite + retrieval,
        # but we want to separate them). Use rewrite_and_normalize_claim directly.
        from rewriting.reformulator import rewrite_and_normalize_claim
        for index, query_id in enumerate(query_ids, start=1):
            claim = rewrite_cache.get(query_id, {}).get("claim")
            if claim is None:
                continue
            print(f"  Rewriting query {index}/{total_queries}: query_id={query_id}")
            rewrite_info = rewrite_and_normalize_claim(claim=claim, tokenizer=tokenizer_rw, model=model_rw)
            rewrite_cache[query_id]["rewrite_info"] = rewrite_info

    else:
        # custom_claim = "Vitamin D reduces the risk of influenza."
        custom_claim = "Smoking causes lung cancer."
        from rewriting.reformulator import rewrite_and_normalize_claim
        print(f"\nRewriting claim: {custom_claim!r}")
        custom_rewrite_info = rewrite_and_normalize_claim(
            claim=custom_claim, tokenizer=tokenizer_rw, model=model_rw
        )

    print("\nFreeing rewrite model from memory...")
    del tokenizer_rw, model_rw
    gc.collect()

    # --- Phase 2: Retrieval, Reranking, Generation ---
    # Lazy imports: sentence_transformers must load after Qwen3 to avoid segfault on Python 3.13
    from retrieval.dense_retriever import DenseRetriever
    from reranking.reranker import RERANKER_MODEL_NAME, load_doc_text_lookup, load_reranker, rerank

    print(f"\nLoading reranker: {RERANKER_MODEL_NAME}")
    reranker = load_reranker()

    dense_retriever = DenseRetriever(
        index_path=DENSE_INDEX_FILE,
        doc_ids_path=DENSE_DOC_IDS_FILE,
        prepared_path=PROCESSED_DATA_PATH,
        model_name=DENSE_MODEL_NAME,
    )

    print(f"Loading doc text lookup from {PROCESSED_DATA_PATH}")
    doc_text_lookup = load_doc_text_lookup(PROCESSED_DATA_PATH)
    print(f"Loaded {len(doc_text_lookup)} document texts.")

    print(f"\nLoading generator model: {GENERATOR_MODEL_NAME}")
    tokenizer_gen, model_gen = load_generator_model(GENERATOR_MODEL_NAME)

    # --- Hybrid retrieval helper (reuses _hybrid_search_dual from hybrid_rewriting) ---
    from pipelines.rewriting.hybrid_rewriting import _hybrid_search_dual

    if run_all_queries:
        gold_verdicts = load_gold_verdicts(queries_path)
        all_predictions = []
        rewrite_success_count = 0
        rewrite_fallback_count = 0
        parse_failure_count = 0
        end_to_end_latencies = []

        for index, query_id in enumerate(query_ids, start=1):
            entry = rewrite_cache.get(query_id)
            if entry is None or "rewrite_info" not in entry:
                continue

            query_start_time = time.perf_counter()

            claim = entry["claim"]
            rewrite_info = entry["rewrite_info"]

            if rewrite_info.get("rewrite_status") == "success":
                rewrite_success_count += 1
            else:
                rewrite_fallback_count += 1

            print(f"Processing query {index}/{total_queries}: query_id={query_id}")

            # Hybrid retrieval
            hybrid_results = _hybrid_search_dual(
                sparse_query=rewrite_info["sparse_query"],
                dense_query=rewrite_info["dense_query"],
                k_bm25=20,
                k_dense=20,
                alpha=0.5,
                dense_retriever=dense_retriever,
            )[:20]

            # Rerank → top 3
            reranked = rerank(
                query=claim,
                hybrid_results=hybrid_results,
                doc_text_lookup=doc_text_lookup,
                reranker=reranker,
                top_n=20,
            )[:3]

            # Build top_docs for generation
            top_docs = [
                {"doc_id": row["doc_id"], "text": doc_text_lookup.get(row["doc_id"], "")}
                for row in reranked
            ]

            # Generate verdict
            gen_result = generate_verdict(
                claim=claim,
                top_docs=top_docs,
                tokenizer=tokenizer_gen,
                model=model_gen,
            )
            end_to_end_elapsed = time.perf_counter() - query_start_time

            end_to_end_latencies.append(end_to_end_elapsed)

            if gen_result["verdict"] == "UNKNOWN":
                parse_failure_count += 1

            all_predictions.append({
                "query_id": query_id,
                "predicted_verdict": gen_result["verdict"],
            })

        # Evaluate verdict accuracy
        verdict_metrics = evaluate_verdict_accuracy(all_predictions, gold_verdicts)
        print(f"\nVerdict Accuracy over {verdict_metrics['evaluated']} queries:")
        print(f"Overall accuracy : {verdict_metrics['accuracy']:.4f}  ({verdict_metrics['correct']}/{verdict_metrics['evaluated']})")
        print("\nPer-class accuracy:")
        for cls, acc in verdict_metrics["per_class_accuracy"].items():
            counts = verdict_metrics["per_class_counts"][cls]
            print(f"  {cls:<20}: {acc:.4f}  ({counts['correct']}/{counts['total']})")

        if verdict_metrics["evaluated"] > 0:
            parse_failure_rate = parse_failure_count / verdict_metrics["evaluated"]
            print("\nGeneration parse diagnostics:")
            print(f"  parse_failure_count : {parse_failure_count}")
            print(f"  parse_failure_rate  : {parse_failure_rate:.4f}  ({parse_failure_count}/{verdict_metrics['evaluated']})")

        if end_to_end_latencies:
            print("\nPer-query end-to-end latency (seconds, retrieval + rerank + generation):")
            print(f"  mean  : {sum(end_to_end_latencies) / len(end_to_end_latencies):.3f}")

        total_rewrites = rewrite_success_count + rewrite_fallback_count
        if total_rewrites > 0:
            print("\nRewriting diagnostics:")
            print(f"  rewrite_success_count : {rewrite_success_count}")
            print(f"  rewrite_fallback_count: {rewrite_fallback_count}")

    else:
        rewrite_info = custom_rewrite_info
        claim = custom_claim

        # Hybrid retrieval
        hybrid_results = _hybrid_search_dual(
            sparse_query=rewrite_info["sparse_query"],
            dense_query=rewrite_info["dense_query"],
            k_bm25=20,
            k_dense=20,
            alpha=0.5,
            dense_retriever=dense_retriever,
        )[:20]

        # Rerank → top 3
        reranked = rerank(
            query=claim,
            hybrid_results=hybrid_results,
            doc_text_lookup=doc_text_lookup,
            reranker=reranker,
            top_n=20,
        )[:3]

        top_docs = [
            {"doc_id": row["doc_id"], "text": doc_text_lookup.get(row["doc_id"], "")}
            for row in reranked
        ]

        gen_result = generate_verdict(
            claim=claim,
            top_docs=top_docs,
            tokenizer=tokenizer_gen,
            model=model_gen,
        )

        print("\nOriginal claim:")
        print(rewrite_info["claim"])
        print("\nSparse rewritten query:")
        print(rewrite_info["sparse_query"])
        print("\nDense rewritten query:")
        print(rewrite_info["dense_query"])

        print("\nTop reranked documents:\n")
        for rank, row in enumerate(reranked, start=1):
            print(f"Rank {rank}")
            print(f"Doc ID      : {row['doc_id']}")
            print(f"Cross Score : {row['cross_score']:.4f}")
            print(f"Hybrid Score: {row['score']:.4f}")
            print("-" * 80)

        print(f"\nVerdict       : {gen_result['verdict']}")
        print(f"\nEvidence Summary:\n{gen_result['evidence_summary']}")
        print(f"\nReasoning:\n{gen_result['reasoning']}")
        print(f"\nCounter Evidence:\n{gen_result['counter_evidence']}")
