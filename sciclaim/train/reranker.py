import random

from sciclaim import config
from sciclaim.evaluation import ndcg_at_k
from sciclaim.train.common import load_training_data, save_training_record, set_seed, write_model_card

# Settings from the coursework fine-tuning recipe; a training config overrides any of them
DEFAULTS = {
    "name": "bge-reranker-large-scifact",
    "base_model": "BAAI/bge-reranker-large",
    "output_dir": "models/bge-reranker-large-scifact",
    "dense_model": "models/mpnet-scifact",
    "epochs": 2,
    "learning_rate": 1e-5,
    "weight_decay": 0.01,
    "batch_size": 2,
    "gradient_accumulation_steps": 4,
    "max_length": 512,
    "hard_negatives_per_query": 2,
    "random_negatives_per_query": 2,
    "negative_pool_k": 30,
    "k": 20,
    "alpha": 0.5,
    "seed": 42,
    "use_all_train": False,
}


# Candidate documents for each claim from the same hybrid retriever used at evaluation time
def retrieve_candidates(cfg: dict, data: dict, query_ids: list) -> dict:
    from sciclaim.pipeline import prepare_indexes
    from sciclaim.retrieval.bm25 import BM25Retriever
    from sciclaim.retrieval.dense import DenseRetriever
    from sciclaim.retrieval.hybrid import HybridRetriever

    prepare_indexes(cfg["dense_model"])
    # Each retriever returns its top k, as at evaluation time; fusing two lists can give up to 2k documents
    hybrid = HybridRetriever(BM25Retriever(), DenseRetriever(cfg["dense_model"]), alpha=cfg["alpha"], k_bm25=cfg["k"], k_dense=cfg["k"])
    return {qid: hybrid.retrieve(data["queries"][qid], k=max(cfg["k"], cfg["negative_pool_k"])) for qid in query_ids}


# Build (claim, relevant document, non-relevant document) training triples
def build_triples(cfg: dict, data: dict, query_ids: list, candidates: dict, rng: random.Random) -> list:
    all_doc_ids = sorted(data["corpus"])
    triples = []
    for qid in query_ids:
        gold = data["qrels"][qid]
        positives = sorted(d for d in gold if d in data["corpus"])
        if not positives:
            continue
        # Hard negatives: highly ranked documents that are not relevant, the ones a reranker must learn to demote
        hard = [r["doc_id"] for r in candidates[qid][: cfg["negative_pool_k"]] if r["doc_id"] not in gold][: cfg["hard_negatives_per_query"]]
        # Random negatives keep the model calibrated on obviously unrelated documents
        blocked = gold | set(hard)
        pool = [d for d in all_doc_ids if d not in blocked]
        negatives = hard + rng.sample(pool, min(cfg["random_negatives_per_query"], len(pool)))
        for pos in positives:
            for neg in negatives:
                triples.append({"claim": data["queries"][qid], "pos_text": data["corpus"][pos]["raw_text"], "neg_text": data["corpus"][neg]["raw_text"]})
    return triples


# Mean nDCG@3 on held-out claims after reranking the top candidates
def validate(reranker, cfg: dict, data: dict, candidates: dict) -> float:
    from sciclaim.reranking import rerank

    scores = []
    for qid in data["dev_ids"]:
        reranked = rerank(data["queries"][qid], candidates[qid][: cfg["k"]], data["corpus"], reranker, top_n=cfg["k"])
        scores.append(ndcg_at_k([r["doc_id"] for r in reranked], data["qrels"][qid], 3))
    return sum(scores) / len(scores) if scores else 0.0


# Fine-tune a cross-encoder reranker with a pairwise loss on hard and random negatives
def train_reranker(overrides: dict) -> dict:
    import torch
    from sentence_transformers import CrossEncoder
    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup

    cfg = {**DEFAULTS, **overrides}
    set_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])
    device = config.get_device()
    data = load_training_data(cfg["use_all_train"])
    output_dir = config.REPO_ROOT / cfg["output_dir"]

    candidates = retrieve_candidates(cfg, data, data["fit_ids"] + data["dev_ids"])
    triples = build_triples(cfg, data, data["fit_ids"], candidates, rng)
    print(f"[train] {len(triples)} triples from {len(data['fit_ids'])} claims; {len(data['dev_ids'])} held-out claims")

    reranker = CrossEncoder(cfg["base_model"], num_labels=1, max_length=cfg["max_length"], device=device)
    tokenizer, model = reranker.tokenizer, reranker.model
    baseline = validate(reranker, cfg, data, candidates) if data["dev_ids"] else None
    if baseline is not None:
        print(f"[train] Held-out nDCG@3 before training: {baseline:.4f}")

    # Tokenise the claim with its relevant and its non-relevant document as two separate batches
    def collate(batch):
        claims = [x["claim"] for x in batch]
        kwargs = {"padding": True, "truncation": True, "max_length": cfg["max_length"], "return_tensors": "pt"}
        return tokenizer(claims, [x["pos_text"] for x in batch], **kwargs), tokenizer(claims, [x["neg_text"] for x in batch], **kwargs)

    # A seeded generator makes the shuffling order repeatable
    loader = DataLoader(triples, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate, generator=torch.Generator().manual_seed(cfg["seed"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    accum = cfg["gradient_accumulation_steps"]
    # The schedule advances once per optimizer update, not once per batch
    total_updates = max(1, -(-len(loader) // accum) * cfg["epochs"])
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_updates), num_training_steps=total_updates)

    loss_log, per_epoch, best = [], [], -1.0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        running = []
        for step, (pos, neg) in enumerate(loader, start=1):
            pos = {k: v.to(device) for k, v in pos.items()}
            neg = {k: v.to(device) for k, v in neg.items()}
            pos_scores = model(**pos).logits.squeeze(-1)
            neg_scores = model(**neg).logits.squeeze(-1)
            # Pairwise logistic loss: push the relevant document's score above the other's
            loss = torch.nn.functional.softplus(neg_scores - pos_scores).mean()
            (loss / accum).backward()
            running.append(loss.item())
            # Small batches are accumulated into one larger effective batch
            if step % accum == 0 or step == len(loader):
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            if step % 25 == 0:
                mean_loss = sum(running[-25:]) / 25
                loss_log.append({"epoch": epoch, "step": step, "loss": mean_loss})
                print(f"[train] Epoch {epoch} step {step}/{len(loader)} loss {mean_loss:.4f}")

        model.eval()
        epoch_record = {"epoch": epoch, "mean_loss": sum(running) / len(running)}
        if data["dev_ids"]:
            score = validate(reranker, cfg, data, candidates)
            epoch_record["dev_ndcg@3"] = score
            print(f"[train] Epoch {epoch}: held-out nDCG@3 {score:.4f}")
            # Keep the epoch that ranks the held-out claims best
            if score > best:
                best = score
                reranker.save_pretrained(str(output_dir))
        per_epoch.append(epoch_record)

    # Without held-out claims there is nothing to select on, so keep the last epoch
    if not data["dev_ids"]:
        reranker.save_pretrained(str(output_dir))

    record = {
        "settings": cfg,
        "n_triples": len(triples),
        "n_fit_claims": len(data["fit_ids"]),
        "n_dev_claims": len(data["dev_ids"]),
        "dev_ndcg@3_before": baseline,
        "per_epoch": per_epoch,
        "loss_log": loss_log,
    }
    save_training_record(cfg["name"], record)
    write_model_card(
        output_dir,
        title="BGE reranker (large) fine-tuned for scientific claim verification (SciFact)",
        base_model=cfg["base_model"],
        description="A cross-encoder that reranks retrieved research abstracts by how relevant they are to a scientific claim.",
        settings={k: cfg[k] for k in ("epochs", "learning_rate", "batch_size", "gradient_accumulation_steps", "max_length", "hard_negatives_per_query", "random_negatives_per_query", "seed", "use_all_train")},
        results={"training triples": len(triples), "held-out nDCG@3 before": baseline if baseline is not None else "not measured", "held-out nDCG@3 after": best if data["dev_ids"] else "not measured (trained on all claims)"},
    )
    print(f"[train] Saved model to {output_dir}")
    return record
