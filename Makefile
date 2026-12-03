# Common tasks. Run `make help` to list them.
.PHONY: help setup index baseline finetuned generation reproduce table test

# Runs that need no training
BASELINE = bm25 dense_minilm dense_mpnet dense_multiqa_minilm dense_scibert dense_pubmedbert \
           hybrid_minilm hybrid_mpnet hybrid_mpnet_rrf \
           hybrid_mpnet_rewrite_short hybrid_mpnet_rewrite_detailed hybrid_mpnet_rewrite_relation \
           hybrid_mpnet_rerank_minilm
# Runs that need the two fine-tuned models
FINETUNED = dense_mpnet_ft hybrid_mpnet_ft hybrid_mpnet_ft_rerank_minilm hybrid_mpnet_ft_rerank_bge_ft
# Runs that generate verdicts
GENERATION = gen_qwen gen_llama gen_qwen_span

help:
	@grep -E '^[a-z]+:.*##' Makefile | sed 's/:.*##/ -/'

setup: ## install dependencies and build the indexes on a fresh machine
	bash scripts/setup_vast.sh

index: ## download SciFact and build the BM25 and default dense index
	uv run sciclaim index

baseline: ## run every experiment that needs no training
	for name in $(BASELINE); do uv run sciclaim eval --config configs/$$name.toml || exit 1; done

finetuned: ## run the experiments that use the fine-tuned models
	for name in $(FINETUNED); do uv run sciclaim eval --config configs/$$name.toml || exit 1; done

generation: ## run the verdict generation experiments
	for name in $(GENERATION); do uv run sciclaim eval --config configs/$$name.toml || exit 1; done

reproduce: baseline finetuned generation table ## regenerate every result and the README table

table: ## rebuild the README results table from results/runs/
	uv run python scripts/make_results_table.py --write

test: ## run the unit tests
	uv run pytest -q
