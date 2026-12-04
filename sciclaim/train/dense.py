import shutil

from sciclaim import config
from sciclaim.evaluation import evaluate_ranking, macro_average
from sciclaim.train.common import load_training_data, save_training_record, set_seed, write_model_card

# Settings from the coursework fine-tuning recipe; a training config overrides any of them
DEFAULTS = {
    "name": "mpnet-scifact",
    "base_model": "sentence-transformers/all-mpnet-base-v2",
    "output_dir": "models/mpnet-scifact",
    "epochs": 3,
    "learning_rate": 2e-5,
    "batch_size": 16,
    "warmup_ratio": 0.1,
    "seed": 42,
    "use_all_train": False,
}


# Rank the whole corpus for each claim with a model held in memory, and score the result
def evaluate_dense_model(model, data: dict, query_ids: list, k: int = 20) -> dict:
    import numpy as np

    doc_ids = list(data["corpus"])
    doc_emb = model.encode([data["corpus"][d]["dense_text"] for d in doc_ids], batch_size=64, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    query_emb = model.encode([data["queries"][q] for q in query_ids], batch_size=64, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    # With unit-length vectors, the dot product is the cosine similarity
    similarity = query_emb @ doc_emb.T
    per_query = []
    for row, qid in zip(similarity, query_ids):
        top = np.argsort(-row)[:k]
        per_query.append(evaluate_ranking([doc_ids[i] for i in top], data["qrels"][qid]))
    return macro_average(per_query)


# Fine-tune a sentence-embedding model on SciFact claim-to-abstract pairs
def train_dense(overrides: dict) -> dict:
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses
    from sentence_transformers.training_args import BatchSamplers

    cfg = {**DEFAULTS, **overrides}
    set_seed(cfg["seed"])
    data = load_training_data(cfg["use_all_train"])
    output_dir = config.REPO_ROOT / cfg["output_dir"]
    checkpoint_dir = output_dir / "checkpoints"
    # Checkpoints left by an interrupted earlier run would be mistaken for this run's epochs
    shutil.rmtree(checkpoint_dir, ignore_errors=True)

    # One training pair per (claim, relevant abstract)
    anchors, positives = [], []
    for qid in data["fit_ids"]:
        for doc_id in sorted(data["qrels"][qid]):
            if doc_id in data["corpus"]:
                anchors.append(data["queries"][qid])
                positives.append(data["corpus"][doc_id]["dense_text"])
    print(f"[train] {len(anchors)} training pairs from {len(data['fit_ids'])} claims; {len(data['dev_ids'])} held-out claims")

    model = SentenceTransformer(cfg["base_model"], device=config.get_device())
    baseline = evaluate_dense_model(model, data, data["dev_ids"]) if data["dev_ids"] else {}
    if baseline:
        print(f"[train] Held-out nDCG@10 before training: {baseline['nDCG@10']:.4f}")

    # Every other abstract in the batch serves as a negative example for each claim
    loss = losses.MultipleNegativesRankingLoss(model)
    args = SentenceTransformerTrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["batch_size"],
        learning_rate=cfg["learning_rate"],
        warmup_ratio=cfg["warmup_ratio"],
        fp16=config.get_device() == "cuda",
        # A claim with two relevant abstracts must not meet its own second abstract as a negative
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="no",
        save_strategy="epoch",
        logging_steps=10,
        seed=cfg["seed"],
        report_to=[],
    )
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=Dataset.from_dict({"anchor": anchors, "positive": positives}), loss=loss)
    trainer.train()

    # With held-out claims, keep the epoch that ranks them best; otherwise keep the last epoch
    per_epoch = []
    best_path, best_score = None, -1.0
    checkpoints = sorted(checkpoint_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if data["dev_ids"]:
        for epoch, path in enumerate(checkpoints, start=1):
            metrics = evaluate_dense_model(SentenceTransformer(str(path), device=config.get_device()), data, data["dev_ids"])
            per_epoch.append({"epoch": epoch, **metrics})
            print(f"[train] Epoch {epoch}: held-out nDCG@10 {metrics['nDCG@10']:.4f}")
            if metrics["nDCG@10"] > best_score:
                best_path, best_score = path, metrics["nDCG@10"]
    else:
        best_path = checkpoints[-1]

    # Keep the chosen epoch's model files; the optimiser state and trainer bookkeeping are not part of the model
    trainer_only = shutil.ignore_patterns("optimizer.pt", "scheduler.pt", "scaler.pt", "rng_state*.pth", "trainer_state.json", "training_args.bin")
    for item in best_path.iterdir():
        if item.is_dir():
            shutil.copytree(item, output_dir / item.name, ignore=trainer_only, dirs_exist_ok=True)
        elif not trainer_only(str(best_path), [item.name]):
            shutil.copy2(item, output_dir / item.name)
    shutil.rmtree(checkpoint_dir)
    # An index built from an earlier version of this model would silently give stale results
    shutil.rmtree(config.dense_index_dir(cfg["output_dir"]), ignore_errors=True)

    record = {
        "settings": cfg,
        "n_pairs": len(anchors),
        "n_fit_claims": len(data["fit_ids"]),
        "n_dev_claims": len(data["dev_ids"]),
        "dev_before": baseline,
        "dev_per_epoch": per_epoch,
        "chosen_epoch": next((e["epoch"] for e in per_epoch if e["nDCG@10"] == best_score), cfg["epochs"]),
        "loss_log": [entry for entry in trainer.state.log_history if "loss" in entry],
    }
    save_training_record(cfg["name"], record)
    write_model_card(
        output_dir,
        title="MPNet fine-tuned for scientific claim retrieval (SciFact)",
        base_model=cfg["base_model"],
        description="A sentence-embedding model fine-tuned to retrieve the research abstracts that support or refute a scientific claim.",
        settings={k: cfg[k] for k in ("epochs", "learning_rate", "batch_size", "warmup_ratio", "seed", "use_all_train")},
        results={"training pairs": len(anchors), "held-out nDCG@10 before": baseline.get("nDCG@10", "not measured"), "held-out nDCG@10 after": best_score if per_epoch else "not measured (trained on all claims)"},
    )
    print(f"[train] Saved model to {output_dir}")
    return record
