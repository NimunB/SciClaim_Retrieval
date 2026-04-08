import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import (
	BM25_COLLECTION_DIR,
	BM25_COLLECTION_FILE,
	BM25_INDEX_DIR,
	CORPUS_PATH,
	PROCESSED_DATA_PATH,
	SCIFACT_DIR,
	SCIFACT_URL,
)
from data.preprocess import download_scifact, preprocess_corpus, load_query_texts, load_query_ids_from_qrels
from evaluation.evaluate import evaluate_retrieval_results
from retrieval.bm25_retriever import bm25_retrieve, build_bm25_collection, build_bm25_index
from rewriting.reformulator import REWRITE_MODEL_NAME, load_rewrite_model, rewrite_and_normalize_claim


def prepare_pipeline():
	"""Prepare resources needed by BM25 rewriting retrieval."""
	if not os.path.exists(CORPUS_PATH):
		print(f"[1/4] Downloading SciFact at {CORPUS_PATH}.")
		try:
			download_scifact()
		except Exception as exc:
			print(f"\n[ERROR] Could not download SciFact: {exc}")
			print("Download manually from:")
			print(f"  {SCIFACT_URL}")
			print(f"and unzip into: {os.path.dirname(SCIFACT_DIR)}")
			sys.exit(1)
	else:
		print("[1/4] SciFact corpus already exists, skipping.")

	if not os.path.exists(PROCESSED_DATA_PATH):
		print("[2/4] Preprocessing corpus...")
		preprocess_corpus(CORPUS_PATH, PROCESSED_DATA_PATH)
		print("     Done.")
	else:
		print("[2/4] Preprocessed corpus already exists, skipping.")

	if not os.path.exists(BM25_COLLECTION_FILE):
		print("[3/4] Building BM25 collection...")
		build_bm25_collection(PROCESSED_DATA_PATH, BM25_COLLECTION_FILE)
		print("     Done.")
	else:
		print("[3/4] BM25 collection already exists, skipping.")

	if not os.path.exists(BM25_INDEX_DIR):
		print("[4/4] Building BM25 index...")
		try:
			build_bm25_index(BM25_COLLECTION_DIR, BM25_INDEX_DIR)
			print("     Done.")
		except RuntimeError as exc:
			print(f"\n[ERROR] {exc}")
			print("\nMake sure Java 21 and pyserini are installed in your environment.")
			sys.exit(1)
	else:
		print("[4/4] BM25 index already exists, skipping.")


def run_pipeline(claim: str, tokenizer, model, k: int = 20):
	"""Claim -> dual rewrite -> sparse branch -> BM25 retrieve."""
	rewritten = rewrite_and_normalize_claim(claim=claim, tokenizer=tokenizer, model=model)
	results = bm25_retrieve(rewritten["sparse_query"], BM25_INDEX_DIR, k=k)
	return rewritten, results


if __name__ == "__main__":
	split = "test"
	run_all_queries = True

	prepare_pipeline()

	print(f"\nLoading rewrite model: {REWRITE_MODEL_NAME}")
	tokenizer_rw, model_rw = load_rewrite_model(REWRITE_MODEL_NAME)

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
			rewrite_info, results = run_pipeline(claim, tokenizer_rw, model_rw, k=20)
			if rewrite_info.get("rewrite_status") == "success":
				rewrite_success_count += 1
			else:
				rewrite_fallback_count += 1
			metrics = evaluate_retrieval_results(
				results,
				query_id=query_id,
				split=split,
				pipelineStage="retrieval",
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
		rewritten_output, retrieved = run_pipeline(claim, tokenizer_rw, model_rw, k=20)

		print("\nOriginal claim:")
		print(rewritten_output["claim"])
		print("\nSparse rewritten query:")
		print(rewritten_output["sparse_query"])

		print("\nTop BM25 rewritten results:\n")
		for rank, row in enumerate(retrieved[:5], start=1):
			print(f"Rank {rank}")
			print(f"Doc ID      : {row['doc_id']}")
			print(f"BM25 Score  : {row['score']:.4f}")
			if row.get("snippet"):
				print(f"Snippet     : {row['snippet']}...")
			print("-" * 80)

# RESULTS FOR TEST:
# Macro-average over 300 queries:
# Recall@1: 0.5382
# nDCG@1: 0.5600
# Recall@3: 0.6984
# nDCG@3: 0.6403
# Recall@5: 0.7426
# nDCG@5: 0.6586

# Rewriting diagnostics:
# rewrite_success_count: 300