import os

import matplotlib

# Use a non-interactive backend so this works in headless environments.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_metric(metric_name, values, output_path):
    x_labels = ["@1", "@3", "@5"]

    plt.figure(figsize=(8, 5))
    plt.plot(x_labels, values["Dense"], marker="o", linewidth=2.2, color="#1f77b4", label="Dense")
    plt.plot(x_labels, values["BM25"], marker="o", linewidth=2.2, color="#d62728", label="BM25")
    plt.plot(x_labels, values["Hybrid"], marker="o", linewidth=2.2, color="#2ca02c", label="Hybrid")

    plt.title(f"{metric_name} Across Dense, BM25, Hybrid")
    plt.xlabel("Cutoff")
    plt.ylabel("Score")
    plt.ylim(0.45, 0.85 if metric_name == "Recall" else 0.75)
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(title="Retrieval Method")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    recall_values = {
        "Dense": [0.4890, 0.6587, 0.7313],
        "BM25": [0.5371, 0.7059, 0.7426],
        "Hybrid": [0.5757, 0.7299, 0.7787],
    }

    ndcg_values = {
        "Dense": [0.5100, 0.5993, 0.6298],
        "BM25": [0.5533, 0.6432, 0.6573],
        "Hybrid": [0.5967, 0.6783, 0.6987],
    }

    results_dir = os.path.dirname(os.path.abspath(__file__))

    plot_metric("Recall", recall_values, os.path.join(results_dir, "retrieval_recall.png"))
    plot_metric("nDCG", ndcg_values, os.path.join(results_dir, "retrieval_ndcg.png"))

    print("Generated: pipelines/retrieval/results/retrieval_recall.png")
    print("Generated: pipelines/retrieval/results/retrieval_ndcg.png")


if __name__ == "__main__":
    main()