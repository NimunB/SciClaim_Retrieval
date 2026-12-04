import argparse
import json
from pathlib import Path

from sciclaim import config


# Options shared by every command that runs the pipeline; None means the option was not given
def add_pipeline_options(parser) -> None:
    parser.add_argument("--config", help="experiment config file; when given, the options below are ignored")
    parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid"])
    parser.add_argument("--dense-model")
    parser.add_argument("--fusion", choices=["weighted", "rrf"])
    parser.add_argument("--alpha", type=float, help="BM25 weight in weighted fusion")
    parser.add_argument("--k", type=int, help="documents retrieved per claim")
    parser.add_argument("--rewrite", action="store_true", help="rewrite the claim into search queries first")
    parser.add_argument("--rerank", action="store_true", help="rerank with the cross-encoder")
    parser.add_argument("--reranker-model")


# Only the options that were actually typed, laid out like a config file
def options_given(args) -> dict:
    retriever = {"type": args.retriever, "dense_model": args.dense_model, "fusion": args.fusion, "alpha": args.alpha, "k": args.k}
    cfg = {"retriever": {key: value for key, value in retriever.items() if value is not None}, "rewrite": {}, "rerank": {}}
    if args.rewrite:
        cfg["rewrite"]["enabled"] = True
    if args.rerank:
        cfg["rerank"]["enabled"] = True
    if args.reranker_model is not None:
        cfg["rerank"]["model"] = args.reranker_model
    return cfg


# Turn command-line options into an experiment config
def config_from_args(args, generate: bool, base_config=None) -> dict:
    from sciclaim.runs import load_config

    if args.config:
        cfg = load_config(args.config)
    elif base_config:
        # Verify and the demo start from the default setup; any option typed changes just that setting
        cfg = load_config(base_config)
        for section, values in options_given(args).items():
            cfg[section].update(values)
    else:
        # Experiments start from the built-in defaults, so a saved run never depends on another config file
        cfg = {**options_given(args), "generate": {"enabled": False}}
    # Commands that must produce a verdict switch generation on regardless of the config
    if generate:
        cfg.setdefault("generate", {})["enabled"] = True
    return cfg


# Build a ready pipeline, creating any missing data or index first
def build_verifier(cfg: dict):
    from sciclaim.pipeline import ClaimVerifier, merge_config, prepare_data, prepare_indexes

    cfg = merge_config(cfg)
    prepare_data()
    prepare_indexes(cfg["retriever"]["dense_model"] if cfg["retriever"]["type"] != "bm25" else None)
    return ClaimVerifier(cfg)


# sciclaim data: download and verify SciFact
def cmd_data(args) -> None:
    from sciclaim.pipeline import prepare_data

    prepare_data()


# sciclaim index: preprocess the corpus and build the BM25 and dense indexes
def cmd_index(args) -> None:
    from sciclaim.pipeline import prepare_data, prepare_indexes

    prepare_data()
    prepare_indexes(args.dense_model)
    print("[index] All indexes ready.")


# sciclaim eval: run one experiment and save it under results/runs/<name>/
def cmd_eval(args) -> None:
    from sciclaim.runs import run_experiment

    from sciclaim.pipeline import merge_config
    from sciclaim.runs import run_name

    cfg = merge_config(config_from_args(args, generate=False))
    # Explicit command-line choices override the config file
    for key in ("split", "limit"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.generate:
        cfg["generate"]["enabled"] = True
    # Without an explicit name, a held-out or sampled run gets its own folder, so it never overwrites the test run
    cfg["name"] = args.name or run_name(cfg)
    metrics = run_experiment(cfg)

    print(f"\n{metrics['name']}: {metrics['n_queries']} {metrics['split']} claims (scored with {metrics['metrics_backend']})")
    for name in ("nDCG@10", "nDCG@3", "Recall@10", "Recall@20", "MRR"):
        m = metrics["ranking"][name]
        print(f"  {name}: {m['mean']:.4f}  (95% CI {m['ci_low']:.4f} to {m['ci_high']:.4f})")
    print(f"  Mean latency per claim: {metrics['latency_seconds']['mean']:.3f}s")
    if "verdict" in metrics:
        v = metrics["verdict"]
        print(f"  Verdict accuracy: {v['accuracy']:.4f} ({v['correct']}/{v['evaluated']}), unparseable: {v['unparseable']}")
        for label, counts in v["per_class_counts"].items():
            print(f"    {label}: {counts['correct']}/{counts['total']}")
        print(f"  Citations valid: {v['citations_valid_rate']:.4f}, citing a relevant document: {v['cites_relevant_rate']:.4f}")


# sciclaim compare: difference between two saved runs, with a significance test
def cmd_compare(args) -> None:
    from sciclaim.runs import compare_runs

    # A bare run name is looked up under results/runs/
    resolve = lambda r: Path(r) if Path(r).exists() else config.RUNS_DIR / r
    result = compare_runs(resolve(args.run_a), resolve(args.run_b), top=args.top)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(f"A = {args.run_a}\nB = {args.run_b}\nClaims compared: {result['n_shared']}\n")
    print(f"{'metric':<12}{'A':>9}{'B':>9}{'B - A':>10}   95% CI of difference    p-value")
    for name, m in result["metrics"].items():
        low, high = m["difference_ci"]
        print(f"{name:<12}{m['a']:>9.4f}{m['b']:>9.4f}{m['difference']:>+10.4f}   [{low:+.4f}, {high:+.4f}]    {m['p_value']:.4f}")
    print("\nClaims that changed most (nDCG@10, B - A):")
    for row in result["largest_changes"]:
        print(f"  {row['delta']:+.3f}  [{row['query_id']}] {row['claim']}")


# sciclaim train: fine-tune a model, or upload a trained one
def cmd_train(args) -> None:
    import tomllib

    if args.what == "push":
        from sciclaim.train.common import push_to_hub

        push_to_hub(args.model_dir, args.repo_id, private=args.private)
        return
    with open(args.config, "rb") as f:
        train_cfg = tomllib.load(f)
    if args.what == "dense":
        from sciclaim.train.dense import train_dense

        train_dense(train_cfg)
    else:
        from sciclaim.train.reranker import train_reranker

        train_reranker(train_cfg)


# sciclaim verify: check one claim and print the verdict with its evidence
def cmd_verify(args) -> None:
    verifier = build_verifier(config_from_args(args, generate=True, base_config=config.DEFAULT_PIPELINE_CONFIG))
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

    launch(build_verifier(config_from_args(args, generate=True, base_config=config.DEFAULT_PIPELINE_CONFIG)), port=args.port)


# Every command and its options
def build_parser():
    parser = argparse.ArgumentParser(prog="sciclaim", description="Verify scientific claims against the SciFact corpus.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("data", help="download and verify SciFact").set_defaults(func=cmd_data)

    p_index = sub.add_parser("index", help="build the BM25 and dense indexes")
    p_index.add_argument("--dense-model", default=config.DENSE_MODEL_NAME)
    p_index.set_defaults(func=cmd_index)

    p_eval = sub.add_parser("eval", help="run an experiment and save it under results/runs/")
    add_pipeline_options(p_eval)
    p_eval.add_argument("--name", help="run folder name")
    p_eval.add_argument("--split", choices=["test", "train", "fit", "dev"])
    p_eval.add_argument("--limit", type=int, help="evaluate a fixed random sample of this many claims")
    p_eval.add_argument("--generate", action="store_true", help="also generate and score verdicts")
    p_eval.set_defaults(func=cmd_eval)

    p_compare = sub.add_parser("compare", help="compare two saved runs")
    p_compare.add_argument("run_a")
    p_compare.add_argument("run_b")
    p_compare.add_argument("--top", type=int, default=10, help="how many changed claims to list")
    p_compare.add_argument("--json", action="store_true", help="print the full result as JSON")
    p_compare.set_defaults(func=cmd_compare)

    p_train = sub.add_parser("train", help="fine-tune or upload a model")
    train_sub = p_train.add_subparsers(dest="what", required=True)
    for what in ("dense", "reranker"):
        p = train_sub.add_parser(what, help=f"fine-tune the {what} model")
        p.add_argument("--config", required=True, help="training config file")
    p_push = train_sub.add_parser("push", help="upload a trained model folder to Hugging Face Hub")
    p_push.add_argument("model_dir")
    p_push.add_argument("repo_id", help="for example your-username/mpnet-scifact")
    p_push.add_argument("--private", action="store_true")
    p_train.set_defaults(func=cmd_train)

    p_verify = sub.add_parser("verify", help="verify one claim")
    p_verify.add_argument("claim")
    add_pipeline_options(p_verify)
    p_verify.set_defaults(func=cmd_verify)

    p_demo = sub.add_parser("demo", help="start the web demo")
    add_pipeline_options(p_demo)
    p_demo.add_argument("--port", type=int, default=7860)
    p_demo.set_defaults(func=cmd_demo)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
