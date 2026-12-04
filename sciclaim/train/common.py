import json
import random
from pathlib import Path

from sciclaim import config
from sciclaim.data import load_corpus, load_qrels, load_queries, split_train_dev


# Fix every source of randomness so a training run can be repeated
def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Load everything training needs: claims, labels, documents, and the fit/held-out split
def load_training_data(use_all_train: bool) -> dict:
    queries = load_queries(config.QUERIES_PATH)
    train_qrels = load_qrels(config.qrels_path("train"))
    corpus = load_corpus(config.PROCESSED_DATA_PATH)
    fit_ids, dev_ids = split_train_dev(train_qrels)
    # The final model is trained on every training claim once the settings are chosen
    if use_all_train:
        fit_ids, dev_ids = sorted(train_qrels, key=int), []
    return {"queries": queries, "qrels": train_qrels, "corpus": corpus, "fit_ids": fit_ids, "dev_ids": dev_ids}


# Folder for one training run's log and metrics (small, committed to the repo)
def training_results_dir(name: str) -> Path:
    path = config.RESULTS_DIR / "training" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


# Save the training record next to the other results
def save_training_record(name: str, record: dict) -> None:
    path = training_results_dir(name) / "training.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Saved training record to {path}")


# Write the README shown on the model's Hugging Face page
def write_model_card(model_dir: Path, title: str, base_model: str, description: str, settings: dict, results: dict) -> None:
    lines = [
        "---",
        f"base_model: {base_model}",
        "datasets:",
        "- BeIR/scifact",
        "language: en",
        "---",
        "",
        f"# {title}",
        "",
        description,
        "",
        "Trained for a scientific claim verification project leveraging RAG and fine-tuning.",
        "",
        "## Training settings",
        "",
    ]
    lines += [f"- {key}: {value}" for key, value in settings.items()]
    lines += ["", "## Results", ""]
    lines += [f"- {key}: {value}" for key, value in results.items()]
    lines += ["", "Trained on the SciFact training claims only; the test claims were never used for training or model selection."]
    (Path(model_dir) / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# Upload a trained model folder to Hugging Face Hub (needs HF_TOKEN with write access)
def push_to_hub(model_dir: str, repo_id: str, private: bool = False) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, private=private, exist_ok=True)
    info = api.upload_folder(folder_path=str(config.resolve_model(model_dir)), repo_id=repo_id, ignore_patterns=["checkpoint-*", "checkpoints/*"])
    print(f"Uploaded {model_dir} to https://huggingface.co/{repo_id}")
    # The commit id is what experiment configs should pin for exact reproducibility
    print(f"Revision: {getattr(info, 'oid', 'see the model page')}")
