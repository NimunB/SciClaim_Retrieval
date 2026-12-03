import argparse
import random
import time

from sciclaim import config


# Options shared by every command that runs the pipeline
def add_pipeline_options(parser) -> None:
    parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="hybrid")
    parser.add_argument("--no-rewrite", action="store_true", help="search with the original claim")
    parser.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder reranker")
    parser.add_argument("--alpha", type=float, default=0.5, help="BM25 weight in hybrid fusion")
    parser.add_argument("--k", type=int, default=20, help="documents retrieved per claim")


# Build the pipeline from command-line options
def build_verifier(args, generate: bool):
    from sciclaim.pipeline import ClaimVerifier

    return ClaimVerifier(
        retriever=args.retriever,
        rewrite=not args.no_rewrite,
        rerank=not args.no_rerank,
        generate=generate,
        alpha=args.alpha,
        k=args.k,
    )


# sciclaim data: download and verify SciFact
def cmd_data(args) -> None:
    from sciclaim.pipeline import prepare_data

    prepare_data()


# sciclaim index: preprocess the corpus and build the BM25 and dense indexes
def cmd_index(args) -> None:
    from sciclaim.pipeline import prepare_data, prepare_indexes

    prepare_data()
    prepare_indexes(args.dense_model)


# sciclaim eval: score the pipeline on the labelled claims of one split
def cmd_eval(args) -> None:
    from sciclaim.data import load_qrels, load_queries
    from sciclaim.evaluation import evaluate_ranking, evaluate_verdict_accuracy, macro_average
    from sciclaim.generation import load_gold_verdicts

    queries = load_queries(config.QUERIES_PATH)
    qrels = load_qrels(config.qrels_path(args.split))
    # Numeric order keeps the query order identical across runs
    query_ids = sorted(qrels, key=int)
    if args.limit:
        # A fixed seed makes the sample the same every time
        query_ids = sorted(random.Random(args.seed).sample(query_ids, min(args.limit, len(query_ids))), key=int)

    verifier = build_verifier(args, generate=args.generate)
    gold_verdicts = load_gold_verdicts(config.QUERIES_PATH) if args.generate else {}

    per_query, predictions, latencies = [], [], []
    statuses = {"success": 0, "fallback": 0, "off": 0}
    for i, qid in enumerate(query_ids, start=1):
        start = time.perf_counter()
        out = verifier.verify(queries[qid]) if args.generate else verifier.search(queries[qid])
        latencies.append(time.perf_counter() - start)
        statuses[out["rewrite"]["rewrite_status"]] += 1
        per_query.append(evaluate_ranking([r["doc_id"] for r in out["results"]], qrels[qid]))
        if args.generate:
            predictions.append({"query_id": qid, "predicted_verdict": out["verdict"]})
        if i % 25 == 0 or i == len(query_ids):
            print(f"  {i}/{len(query_ids)} claims done")

    print(f"\nRanking metrics, macro-averaged over {len(per_query)} {args.split} claims:")
    for name, value in macro_average(per_query).items():
        print(f"  {name}: {value:.4f}")
    print(f"Rewrites: {statuses['success']} succeeded, {statuses['fallback']} fell back, {statuses['off']} not attempted")
    print(f"Mean latency per claim: {sum(latencies) / len(latencies):.3f}s")

    if args.generate:
        acc = evaluate_verdict_accuracy(predictions, gold_verdicts)
        unparsed = sum(1 for p in predictions if p["predicted_verdict"] == "UNKNOWN")
        print(f"\nVerdict accuracy: {acc['accuracy']:.4f} ({acc['correct']}/{acc['evaluated']})")
        for label, counts in acc["per_class_counts"].items():
            print(f"  {label}: {counts['correct']}/{counts['total']}")
        print(f"Unparseable verdicts: {unparsed}/{len(predictions)}")


# sciclaim verify: check one claim and print the verdict with its evidence
def cmd_verify(args) -> None:
    verifier = build_verifier(args, generate=True)
    out = verifier.verify(args.claim)
    print(f"\nClaim: {out['claim']}")
    print(f"Verdict: {out['verdict']}")
    print(f"\nReasoning:\n{out['reasoning']}")
    print("\nEvidence:")
    for rank, row in enumerate(out["evidence"], start=1):
        title = verifier.corpus.get(str(row["doc_id"]), {}).get("title", "")
        print(f"  [{rank}] doc {row['doc_id']}: {title}")


# sciclaim demo: start the web interface
def cmd_demo(args) -> None:
    from sciclaim.demo import launch

    launch(build_verifier(args, generate=True), port=args.port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="sciclaim", description="Verify scientific claims against the SciFact corpus.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("data", help="download and verify SciFact").set_defaults(func=cmd_data)

    p_index = sub.add_parser("index", help="build the BM25 and dense indexes")
    p_index.add_argument("--dense-model", default=config.DENSE_MODEL_NAME)
    p_index.set_defaults(func=cmd_index)

    p_eval = sub.add_parser("eval", help="evaluate on labelled claims")
    add_pipeline_options(p_eval)
    p_eval.add_argument("--split", choices=["train", "test"], default="test")
    p_eval.add_argument("--generate", action="store_true", help="also generate and score verdicts")
    p_eval.add_argument("--limit", type=int, default=0, help="evaluate a random sample of this many claims")
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.set_defaults(func=cmd_eval)

    p_verify = sub.add_parser("verify", help="verify one claim")
    p_verify.add_argument("claim")
    add_pipeline_options(p_verify)
    p_verify.set_defaults(func=cmd_verify)

    p_demo = sub.add_parser("demo", help="start the web demo")
    add_pipeline_options(p_demo)
    p_demo.add_argument("--port", type=int, default=7860)
    p_demo.set_defaults(func=cmd_demo)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
