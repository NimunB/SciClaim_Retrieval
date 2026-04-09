import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import (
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
from rewriting.reformulator import REWRITE_MODEL_NAME, load_rewrite_model, rewrite_and_normalize_claim


def prepare_pipeline():
	"""Prepare resources needed by dense rewriting retrieval."""
	if not os.path.exists(CORPUS_PATH):
		print(f"[1/3] Downloading SciFact at {CORPUS_PATH}.")
		try:
			download_scifact()
		except Exception as exc:
			print(f"\n[ERROR] Could not download SciFact: {exc}")
			print("Download manually from:")
			print(f"  {SCIFACT_URL}")
			print(f"and unzip into: {os.path.dirname(SCIFACT_DIR)}")
			sys.exit(1)
	else:
		print("[1/3] SciFact corpus already exists, skipping.")

	if not os.path.exists(PROCESSED_DATA_PATH):
		print("[2/3] Preprocessing corpus...")
		preprocess_corpus(CORPUS_PATH, PROCESSED_DATA_PATH)
		print("     Done.")
	else:
		print("[2/3] Preprocessed corpus already exists, skipping.")

	if not os.path.exists(DENSE_INDEX_FILE) or not os.path.exists(DENSE_DOC_IDS_FILE):
		from retrieval.dense_retriever import build_dense_index
		print("[3/3] Building dense index...")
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
		print("[3/3] Dense index already exists, skipping.")


def run_pipeline(claim: str, tokenizer, model, dense_retriever, k: int = 20):
	"""Claim -> dual rewrite -> dense branch -> dense retrieve."""
	rewritten = rewrite_and_normalize_claim(claim=claim, tokenizer=tokenizer, model=model)
	results = dense_retriever.retrieve(rewritten["dense_query"], k=k)
	return rewritten, results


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
			rewrite_info, results = run_pipeline(claim, tokenizer_rw, model_rw, dense_retriever, k=20)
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
		rewritten_output, retrieved = run_pipeline(claim, tokenizer_rw, model_rw, dense_retriever, k=20)

		print("\nOriginal claim:")
		print(rewritten_output["claim"])
		print("\nDense rewritten query:")
		print(rewritten_output["dense_query"])

		print("\nTop dense rewritten results:\n")
		for rank, row in enumerate(retrieved[:5], start=1):
			print(f"Rank {rank}")
			print(f"Doc ID      : {row['doc_id']}")
			print(f"Dense Score : {row['score']:.4f}")
			if row.get("title"):
				print(f"Title       : {row['title']}")
			print("-" * 80)

