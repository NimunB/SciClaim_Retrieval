# Scientific Claim Verifier

A retrieval-augmented generation (RAG) system that checks a scientific claim against the research literature and shows its evidence.

**Demo video:** https://youtu.be/HhJYDvYHS_k

![The demo answering a claim with a Supports verdict](docs/screenshots/supports_1.png)

## The problem

Ask a language model whether "vitamin D reduces the risk of influenza" and it will answer fluently, whether or not it has seen any evidence. An answer with no source behind it can be persuasive and wrong, and the reader has no way to check it.

The fix is to make the model answer from documents it was given, and say which ones. That only works if each step holds up:

1. **Search** has to find the right papers among thousands.
2. **Reading** has to stay tied to what those papers say, including admitting when they do not settle the question.
3. **Measurement** has to show which parts of the system help, so choices rest on evidence and not on what sounds advanced.

This project builds that system for scientific claims and measures every step.

## What it does

Type a claim. The tool searches 5,183 research abstracts, hands the three most relevant to a language model, and returns a verdict with reasoning that cites the abstracts it used:

- **Supports:** the evidence backs the claim.
- **Refutes:** the evidence contradicts it.
- **Not enough info:** the abstracts found do not settle it.

It is built and tested on [SciFact](https://github.com/allenai/scifact), a benchmark of claims written by experts, each labelled against the abstracts that support or refute it.

Every design choice below is backed by a saved experiment that anyone can rerun. The numbers in this README are generated from those saved runs.

## Results at a glance

Measured on the 300 test claims of the [SciFact](https://github.com/allenai/scifact) benchmark, which no model here was trained or tuned on.

| Stage | Measure | Result |
|---|---|---|
| Keyword search alone (BM25) | nDCG@10 | 0.679 |
| Hybrid search with the fine-tuned embedding model | nDCG@10 | **0.765** |
| Same, share of claims' relevant abstracts found in the top 20 | Recall@20 | 0.928 |
| Verdicts from the default pipeline | Accuracy | **0.607** |
| Verdict runs repeated from scratch | Verdicts changed | 0 of 300 |

nDCG@10 scores how well the top ten results are ordered, from 0 to 1.

## How it works

```mermaid
flowchart LR
    A[Claim] --> B[Keyword search<br/>BM25]
    A --> C[Embedding search<br/>fine-tuned MPNet + FAISS]
    B --> D[Score fusion<br/>equal weights]
    C --> D
    D --> E[Top 3 abstracts,<br/>read whole]
    E --> F[Language model<br/>Qwen2.5-3B]
    F --> G[Verdict, reasoning,<br/>citations]
```

- **Keyword search** uses BM25 through [Pyserini](https://github.com/castorini/pyserini).
- **Embedding search** uses [`nimunb/mpnet-scifact`](https://huggingface.co/nimunb/mpnet-scifact), an MPNet model fine-tuned for this project, with a FAISS index.
- **Fusion** rescales both score lists to 0–1 and averages them.
- **Verdicts** come from the open-weight model Qwen2.5-3B-Instruct with greedy decoding, so the same claim always gets the same answer.
- **Optional steps**, off by default because they did not earn their cost: query rewriting, and a fine-tuned reranker ([`nimunb/bge-reranker-large-scifact`](https://huggingface.co/nimunb/bge-reranker-large-scifact)).

## Why it is built this way

Each choice was tested, and differences are reported with a paired significance test on the same 300 claims. A p-value under 0.05 is treated as a real difference.

### 1. The measuring itself was checked first

Keyword search scores nDCG@10 of 0.679 here, the same figure [Pyserini publishes](https://castorini.github.io/pyserini/2cr/beir.html) for SciFact. A test in this repo asserts it, so later numbers rest on a harness that agrees with an outside reference.

### 2. Hybrid search beats either method alone

![Retrieval quality by method](results/charts/retrieval.png)

| Method | nDCG@10 |
|---|---|
| Keyword search (BM25) | 0.679 |
| Embedding search (MPNet, off the shelf) | 0.655 |
| Both combined | 0.730 |

Combining them is better than keyword search by 0.052 and better than embedding search by 0.076 (both p = 0.0001). The two methods miss different abstracts, so each covers for the other.

### 3. Fine-tuning the embedding model was the biggest single gain

The embedding model was fine-tuned on SciFact's training claims. The number of training rounds was chosen on a held-out fifth of those claims, never on the test set.

| Method | Off the shelf | Fine-tuned | Difference |
|---|---|---|---|
| Embedding search | 0.655 | 0.724 | +0.070 (p = 0.0001) |
| Hybrid search | 0.730 | 0.765 | +0.035 (p = 0.0001) |

### 4. A reranker was tested four ways and left optional

A reranker re-reads the top 20 results with a slower, more careful model and reorders them.

![Effect of the reranker on the top results](results/charts/rerankers.png)

| Reranker | nDCG@3 | Against no reranker |
|---|---|---|
| None | 0.723 | |
| MiniLM (MS MARCO), off the shelf | 0.656 | Worse (p = 0.0001) |
| BGE base, off the shelf | 0.684 | Worse (p = 0.009) |
| BGE large, off the shelf | 0.712 | No real difference (p = 0.43) |
| BGE large, fine-tuned for this project | 0.738 | No real difference (p = 0.39) |

Off-the-shelf rerankers trained on web search made scientific results worse. Fine-tuning fixed that, but the fine-tuned reranker's lead over no reranker is within what chance would produce, and it makes search about 33 times slower (0.52 seconds per claim against 0.016). It also did not improve verdicts. So it ships as an option, off by default.

![Quality against time per claim](results/charts/latency.png)

### 5. The language model reads whole abstracts

The first version cut each abstract to 1,000 characters before showing it to the model. Error analysis pointed at that step: search was already finding the right paper for 120 of 124 "supports" claims and 53 of 64 "refutes" claims, yet the model got few "refutes" claims right. Most abstracts are longer than 1,000 characters, and the conclusion sits at the end.

Three ways of showing evidence were compared on 162 held-out claims:

| Evidence shown to the model | Held-out accuracy | "Refutes" claims right (of 34) |
|---|---|---|
| Abstracts cut at 1,000 characters | 0.562 | 6 |
| Sentences picked by an extraction model (SpanBERT) | 0.580 | 10 |
| Whole abstracts | 0.630 | 18 |

Whole abstracts were the only option reliably better than the cut (p = 0.035), so they became the default. On the test set the gain held:

| Setup (Qwen, hybrid search, no reranker) | Test accuracy |
|---|---|
| Abstracts cut at 1,000 characters | 0.543 |
| Whole abstracts (default) | **0.607** (p = 0.005) |

A rule written before the experiment would have picked extracted sentences, because whole abstracts did not beat them with statistical certainty. That rule was overridden in favour of the only option with a reliable gain. The choice was made on held-out numbers only, before whole abstracts had been run on the test set.

Qwen2.5-3B was chosen over Llama-3.2-3B because it was 0.08 more accurate in the same setup (p = 0.023). Llama almost never answers "not enough info": 9 times in 300 claims.

![Verdict accuracy by class](results/charts/verdicts.png)

## What was tried and did not help

Negative results are kept in the repo with their runs.

| Idea | Result | Decision |
|---|---|---|
| Rewriting the claim into search queries with a language model (three prompts) | Two prompts made no difference (p = 0.89, p = 0.85); the third made search worse by 0.033 (p = 0.002) | Off by default |
| Reciprocal rank fusion instead of score fusion | Worse by 0.021 (p = 0.010) | Score fusion kept |
| Tuning BM25's settings | +0.007 on held-out claims, within noise | Defaults kept, which also keeps the published 0.679 reproducible |
| Science-specific embedding models (SciBERT, PubMedBERT) | 0.502 and 0.603, below general-purpose MPNet at 0.655 | MPNet used |
| A larger general embedding model (MPNet over MiniLM) off the shelf | No real difference (p = 0.73) | MPNet used because it was the one fine-tuned |

## Where it fails

- **"Not enough info" is the weak spot.** The model answers it correctly for 50 of 112 such test claims. For the rest it gives a firm verdict: "supports" 37 times and "refutes" 25 times. In SciFact every one of these claims still has an on-topic paper, so good search hands the model something that looks like evidence.
- **"Refutes" is right less than half the time** (30 of 64), even after the whole-abstract fix.
- **Citations are not guaranteed.** The reasoning cites one of the three abstracts by number for 68% of claims.
- **The corpus is fixed.** The tool only knows the 5,183 SciFact abstracts. It is a demonstration of the method, not a general fact-checker, and its verdicts are not medical advice.
- **The models are small.** A 3-billion-parameter model was used so that every result can be reproduced on one rented GPU.

![Confusion tables for the verdict runs](results/charts/confusion.png)

## What the demo returns

| Verdict | Claim and verdict | Reasoning and evidence |
|---|---|---|
| Supports | ![Supports, top of page](docs/screenshots/supports_1.png) | ![Supports, reasoning and evidence](docs/screenshots/supports_2.png) |
| Refutes | ![Refutes, top of page](docs/screenshots/refutes_1.png) | ![Refutes, reasoning and evidence](docs/screenshots/refutes_2.png) |
| Not enough info | ![Not enough info, top of page](docs/screenshots/not_enough_info_1.png) | ![Not enough info, reasoning and evidence](docs/screenshots/not_enough_info_2.png) |

## Run it

The project needs Python 3.12, Java 21 (for Pyserini) and [uv](https://docs.astral.sh/uv/). A GPU with 24 GB of memory runs everything; the verdict step is slow without one.

On Ubuntu 22.04 or newer, one script installs Java and uv, installs the locked dependencies, downloads and checksums SciFact, and builds the indexes:

```bash
git clone https://github.com/NimunB/scientific-claim-verifier.git
cd scientific-claim-verifier
bash scripts/setup_vast.sh
source ~/.bashrc
```

On other systems, install Java 21 and uv yourself, then run `uv sync --frozen` and `uv run sciclaim index`.

Start the demo, or check one claim from the terminal:

```bash
uv run sciclaim demo
uv run sciclaim verify "Vitamin D supplements reduce the risk of migraine in adults."
```

Both use the default pipeline in [`configs/gen_default.toml`](configs/gen_default.toml). No Hugging Face token is needed for it. A token is only needed for the Llama experiments, because that model is gated; export it as `HF_TOKEN` in your terminal.

## Reproduce the results

```bash
make reproduce
```

This reruns all 32 test-set experiments, rebuilds the results table in this README and redraws the charts. It takes roughly five to six hours on one 24 GB GPU, almost all of it in the seven verdict experiments. The two fine-tuned models are downloaded from the Hugging Face Hub at pinned revisions; `uv run sciclaim train` with the files in [`configs/train/`](configs/train/) retrains them.

What makes the results repeatable:

- **One config file per experiment** in [`configs/`](configs/), and one saved folder per run in [`results/runs/`](results/runs/) holding the config, metrics with confidence intervals, per-claim scores, the ranked list, every generated answer, and the code commit, package versions and model revisions used.
- **Pinned everything.** Dependencies are locked in `uv.lock`, every model is pinned to a revision, the dataset is verified by checksum, and seeds are fixed.
- **A fixed held-out split.** Every choice (training rounds, fusion weight, how evidence is shown) was made on held-out training claims. The test set is used only to report.
- **Checked, not assumed.** The retrieval experiments were rerun from a clean checkout and matched byte for byte. Five verdict experiments were rerun and 0 of 300 verdicts changed in any of them ([summary](results/repeatability_summary.json)).
- **Tests.** `make test` runs the test suite, including one that asserts the published BM25 figure and one that runs the whole pipeline end to end on a small made-up corpus.

Compare any two saved runs, with the significance test and the claims that changed most:

```bash
uv run sciclaim compare hybrid_mpnet hybrid_mpnet_ft
```

## Repository layout

| Path | What it holds |
|---|---|
| `sciclaim/` | The package: data, retrieval, reranking, rewriting, generation, evaluation, training, command line and demo |
| `configs/` | One file per experiment; `configs/train/` for fine-tuning, `configs/dev/` for the held-out comparisons |
| `results/runs/` | One folder per saved experiment |
| `results/charts/`, `results/training/`, `results/tuning/` | Generated charts, training records and held-out tuning results |
| `scripts/` | Setup, the results table and chart generators, and the tuning and repeatability scripts |
| `tests/` | Unit tests and the end-to-end test |

## Full results

<details>
<summary>Every test-set experiment (generated from the saved runs)</summary>

<!-- results:start -->
| Run | nDCG@10 (95% CI) | nDCG@3 | Recall@10 | Recall@20 | MRR |
|---|---|---|---|---|---|
| `bm25` | 0.679 (0.633 to 0.719) | 0.643 | 0.804 | 0.852 | 0.649 |
| `bm25_rewrite_detailed` | 0.683 (0.640 to 0.725) | 0.640 | 0.814 | 0.854 | 0.653 |
| `dense_minilm` | 0.650 (0.608 to 0.692) | 0.599 | 0.788 | 0.837 | 0.613 |
| `dense_minilm_rewrite_detailed` | 0.652 (0.610 to 0.694) | 0.600 | 0.787 | 0.836 | 0.616 |
| `dense_mpnet` | 0.655 (0.612 to 0.700) | 0.600 | 0.790 | 0.853 | 0.620 |
| `dense_mpnet_rewrite_detailed` | 0.654 (0.613 to 0.698) | 0.597 | 0.790 | 0.849 | 0.620 |
| `dense_multiqa_minilm` | 0.543 (0.496 to 0.592) | 0.504 | 0.658 | 0.710 | 0.518 |
| `dense_multiqa_minilm_rewrite_detailed` | 0.545 (0.496 to 0.594) | 0.493 | 0.666 | 0.744 | 0.519 |
| `dense_scibert` | 0.502 (0.458 to 0.545) | 0.438 | 0.659 | 0.749 | 0.469 |
| `dense_scibert_rewrite_detailed` | 0.500 (0.453 to 0.543) | 0.439 | 0.653 | 0.732 | 0.468 |
| `dense_pubmedbert` | 0.603 (0.556 to 0.645) | 0.540 | 0.760 | 0.839 | 0.565 |
| `dense_pubmedbert_rewrite_detailed` | 0.606 (0.558 to 0.650) | 0.547 | 0.753 | 0.825 | 0.570 |
| `dense_mpnet_ft` | 0.724 (0.687 to 0.763) | 0.677 | 0.862 | 0.923 | 0.691 |
| `hybrid_minilm` | 0.727 (0.685 to 0.766) | 0.681 | 0.853 | 0.877 | 0.693 |
| `hybrid_mpnet` | 0.730 (0.689 to 0.770) | 0.682 | 0.846 | 0.892 | 0.701 |
| `hybrid_mpnet_rrf` | 0.709 (0.671 to 0.748) | 0.657 | 0.843 | 0.899 | 0.675 |
| `hybrid_mpnet_ft` | 0.765 (0.726 to 0.803) | 0.723 | 0.884 | 0.928 | 0.735 |
| `hybrid_mpnet_rewrite_short` | 0.729 (0.687 to 0.769) | 0.683 | 0.847 | 0.906 | 0.702 |
| `hybrid_mpnet_rewrite_detailed` | 0.729 (0.686 to 0.769) | 0.687 | 0.839 | 0.906 | 0.706 |
| `hybrid_mpnet_rewrite_relation` | 0.698 (0.654 to 0.739) | 0.651 | 0.825 | 0.894 | 0.667 |
| `hybrid_mpnet_rerank_minilm` | 0.697 (0.653 to 0.738) | 0.651 | 0.829 | 0.892 | 0.668 |
| `hybrid_mpnet_ft_rerank_minilm` | 0.704 (0.661 to 0.743) | 0.656 | 0.839 | 0.928 | 0.676 |
| `hybrid_mpnet_ft_rerank_bge_base` | 0.733 (0.692 to 0.774) | 0.684 | 0.860 | 0.928 | 0.704 |
| `hybrid_mpnet_ft_rerank_bge_large` | 0.756 (0.714 to 0.795) | 0.712 | 0.871 | 0.928 | 0.729 |
| `hybrid_mpnet_ft_rerank_bge_ft` | 0.784 (0.747 to 0.821) | 0.738 | 0.905 | 0.928 | 0.754 |

| Run | Verdict accuracy (95% CI) | Supports | Refutes | Not enough info | Unparseable | Citations valid | Seconds per claim |
|---|---|---|---|---|---|---|---|
| `gen_qwen` | 0.527 (0.473 to 0.587) | 0.734 | 0.219 | 0.473 | 0/300 | 0.640 | 8.20 |
| `gen_qwen_no_rerank` | 0.543 (0.493 to 0.600) | 0.758 | 0.297 | 0.446 | 0/300 | 0.680 | 7.99 |
| `gen_llama` | 0.447 (0.393 to 0.503) | 0.823 | 0.422 | 0.045 | 1/300 | 0.537 | 6.35 |
| `gen_qwen_span` | 0.567 (0.513 to 0.620) | 0.710 | 0.344 | 0.536 | 0/300 | 0.627 | 7.85 |
| `gen_llama_span` | 0.460 (0.403 to 0.513) | 0.766 | 0.547 | 0.071 | 0/300 | 0.590 | 5.97 |
| `gen_qwen_span_no_rerank` | 0.547 (0.490 to 0.603) | 0.742 | 0.359 | 0.438 | 0/300 | 0.627 | 7.65 |
| `gen_default` | 0.607 (0.553 to 0.660) | 0.823 | 0.469 | 0.446 | 0/300 | 0.683 | 8.44 |

All runs use the 300 SciFact test claims. Each row is generated from `results/runs/<run>/metrics.json`.
<!-- results:end -->

</details>

## Credits

This started as a group project for an information retrieval course. The benchmark of embedding models and the first fine-tuning recipes come from that coursework and my teammates' work on it. I then rebuilt the project as this package: the evaluation harness with saved runs, retrained and published models, the held-out methodology, the verdict analysis, the tests and the demo.

The data is the [SciFact](https://github.com/allenai/scifact) dataset (Wadden et al., 2020) in its [BEIR](https://github.com/beir-cellar/beir) form.
