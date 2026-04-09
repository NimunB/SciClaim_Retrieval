import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import (
	BM25_COLLECTION_DIR,
	BM25_COLLECTION_FILE,
	BM25_INDEX_DIR,
	CORPUS_PATH,
	DENSE_DOC_IDS_FILE,
	DENSE_INDEX_DIR,
	DENSE_INDEX_FILE,
	DENSE_MODEL_NAME,
	PROCESSED_DATA_PATH,
	SCIFACT_DIR,
	SCIFACT_URL,
)
from data.preprocess import download_scifact, preprocess_corpus, load_query_texts, load_query_ids_from_qrels
from evaluation.evaluate import evaluate_retrieval_results
from retrieval.bm25_retriever import bm25_retrieve, build_bm25_collection, build_bm25_index
from retrieval.hybrid_retriever import minmax_normalize
from rewriting.reformulator import REWRITE_MODEL_NAME, load_rewrite_model, rewrite_and_normalize_claim


def prepare_pipeline():
	"""Prepare resources needed by hybrid rewriting retrieval."""
	if not os.path.exists(CORPUS_PATH):
		print(f"[1/5] Downloading SciFact at {CORPUS_PATH}.")
		try:
			download_scifact()
		except Exception as exc:
			print(f"\n[ERROR] Could not download SciFact: {exc}")
			print("Download manually from:")
			print(f"  {SCIFACT_URL}")
			print(f"and unzip into: {os.path.dirname(SCIFACT_DIR)}")
			sys.exit(1)
	else:
		print("[1/5] SciFact corpus already exists, skipping.")

	if not os.path.exists(PROCESSED_DATA_PATH):
		print("[2/5] Preprocessing corpus...")
		preprocess_corpus(CORPUS_PATH, PROCESSED_DATA_PATH)
		print("     Done.")
	else:
		print("[2/5] Preprocessed corpus already exists, skipping.")

	if not os.path.exists(BM25_COLLECTION_FILE):
		print("[3/5] Building BM25 collection...")
		build_bm25_collection(PROCESSED_DATA_PATH, BM25_COLLECTION_FILE)
		print("     Done.")
	else:
		print("[3/5] BM25 collection already exists, skipping.")

	if not os.path.exists(BM25_INDEX_DIR):
		print("      Building BM25 index...")
		try:
			build_bm25_index(BM25_COLLECTION_DIR, BM25_INDEX_DIR)
			print("     Done.")
		except RuntimeError as exc:
			print(f"\n[ERROR] {exc}")
			print("\nMake sure Java 21 and pyserini are installed in your environment.")
			sys.exit(1)
	else:
		print("      BM25 index already exists, skipping.")

	if not os.path.exists(DENSE_INDEX_FILE) or not os.path.exists(DENSE_DOC_IDS_FILE):
		from retrieval.dense_retriever import build_dense_index
		print("[4/5] Building dense index...")
		os.makedirs(DENSE_INDEX_DIR, exist_ok=True)
		build_dense_index(
			prepared_path=PROCESSED_DATA_PATH,
			index_path=DENSE_INDEX_FILE,
			doc_ids_path=DENSE_DOC_IDS_FILE,
			model_name=DENSE_MODEL_NAME,
			batch_size=64,
		)
		print("     Done.")
	else:
		print("[4/5] Dense index already exists, skipping.")


def _hybrid_search_dual(sparse_query: str, dense_query: str, k_bm25: int, k_dense: int, alpha: float, dense_retriever):
	"""Fuse BM25 and dense scores from two rewritten queries.

	This mirrors the notebook design:
	- sparse_query drives BM25 retrieval
	- dense_query drives dense retrieval
	- scores are min-max normalized separately before weighted fusion
	"""
	bm25_results = bm25_retrieve(sparse_query, BM25_INDEX_DIR, k=k_bm25)
	dense_results = dense_retriever.retrieve(dense_query, k=k_dense)

	bm25_scores = {row["doc_id"]: row["score"] for row in bm25_results}
	dense_scores = {row["doc_id"]: row["score"] for row in dense_results}

	bm25_norm = minmax_normalize(bm25_scores)
	dense_norm = minmax_normalize(dense_scores)

	all_doc_ids = set(bm25_norm.keys()) | set(dense_norm.keys())
	fused = []
	for doc_id in all_doc_ids:
		b_score = bm25_norm.get(doc_id, 0.0)
		d_score = dense_norm.get(doc_id, 0.0)
		final_score = alpha * b_score + (1.0 - alpha) * d_score
		fused.append(
			{
				"doc_id": doc_id,
				"score": final_score,
				"bm25_score": b_score,
				"dense_score": d_score,
			}
		)

	fused.sort(key=lambda row: row["score"], reverse=True)
	return fused


def run_pipeline(claim: str, tokenizer, model, dense_retriever, k: int = 20, alpha: float = 0.5):
	"""Claim -> dual rewrite -> BM25 + dense -> weighted fusion -> top-k."""
	rewritten = rewrite_and_normalize_claim(claim=claim, tokenizer=tokenizer, model=model)
	fused = _hybrid_search_dual(
		sparse_query=rewritten["sparse_query"],
		dense_query=rewritten["dense_query"],
		k_bm25=k,
		k_dense=k,
		alpha=alpha,
		dense_retriever=dense_retriever,
	)
	return rewritten, fused[:k]


if __name__ == "__main__":
	split = "test"
	run_all_queries = True

	prepare_pipeline()

	print(f"\nLoading rewrite model: {REWRITE_MODEL_NAME}")
	tokenizer_rw, model_rw = load_rewrite_model(REWRITE_MODEL_NAME)

	from retrieval.dense_retriever import DenseRetriever
	dense_retriever = DenseRetriever(
		index_path=DENSE_INDEX_FILE,
		doc_ids_path=DENSE_DOC_IDS_FILE,
		prepared_path=PROCESSED_DATA_PATH,
		model_name=DENSE_MODEL_NAME,
	)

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
			rewrite_info, results = run_pipeline(claim, tokenizer_rw, model_rw, dense_retriever, k=20, alpha=0.5)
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
		rewritten_output, retrieved = run_pipeline(claim, tokenizer_rw, model_rw, dense_retriever, k=20, alpha=0.5)

		print("\nOriginal claim:")
		print(rewritten_output["claim"])
		print("\nSparse rewritten query:")
		print(rewritten_output["sparse_query"])
		print("\nDense rewritten query:")
		print(rewritten_output["dense_query"])

		print("\nTop hybrid rewritten results:\n")
		for rank, row in enumerate(retrieved[:5], start=1):
			print(f"Rank {rank}")
			print(f"Doc ID      : {row['doc_id']}")
			print(f"Final Score : {row['score']:.4f}")
			print(f"BM25 Score  : {row['bm25_score']:.4f}")
			print(f"Dense Score : {row['dense_score']:.4f}")
			print("-" * 80)

# RESULTS FOR TEST:
# Macro-average over 300 queries:
# Recall@1: 0.5832
# nDCG@1: 0.6067
# Recall@3: 0.7433
# nDCG@3: 0.6913
# Recall@5: 0.7814
# nDCG@5: 0.7070

# Rewriting diagnostics:
# rewrite_success_count: 300
# rewrite_fallback_count: 0