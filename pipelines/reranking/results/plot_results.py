import os

import matplotlib

# Use a non-interactive backend so this works in headless environments.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Hybrid Rewriting results (dotted lines — baseline being compared against)
RECALL_REWRITING = {
    "Hybrid Rewriting": [0.5832, 0.7433],
}

NDCG_REWRITING = {
    "Hybrid Rewriting": [0.6067, 0.6913],
}

# Hybrid Rewriting + Reranking results (solid lines)
RECALL_RERANKING = {
    "Hybrid Reranking": [0.5519, 0.6977],
}

NDCG_RERANKING = {
    "Hybrid Reranking": [0.5767, 0.6471],
}

COLOR = "#2ca02c"   # green, matching the Hybrid colour used in rewriting plots

X_LABELS = ["@1", "@3"]


def plot_metric(metric_name, rewriting_values, reranking_values, output_path):
    plt.figure(figsize=(7, 5))

    rw_vals = rewriting_values["Hybrid Rewriting"]
    rr_vals = reranking_values["Hybrid Reranking"]

    # Dotted line for rewriting (baseline)
    plt.plot(X_LABELS, rw_vals, marker="o", linewidth=1.8,
             linestyle=":", color=COLOR, alpha=0.8, label="Hybrid Rewriting")

    # Solid line for reranking
    plt.plot(X_LABELS, rr_vals, marker="o", linewidth=2.2,
             linestyle="-", color=COLOR, label="Hybrid Reranking")

    # Annotate each point
    for x, rw, rr in zip(X_LABELS, rw_vals, rr_vals):
        plt.annotate(f"{rw:.4f}", (x, rw), textcoords="offset points",
                     xytext=(-22,  7), fontsize=8, color=COLOR)
        plt.annotate(f"{rr:.4f}", (x, rr), textcoords="offset points",
                     xytext=(-22, -14), fontsize=8, color=COLOR)

    y_max = 0.85 if metric_name == "Recall" else 0.75
    plt.title(f"{metric_name}: Hybrid Rewriting vs Hybrid Reranking")
    plt.xlabel("Cutoff")
    plt.ylabel("Score")
    plt.ylim(0.45, y_max)
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(title="Pipeline", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    results_dir = os.path.dirname(os.path.abspath(__file__))

    plot_metric(
        "Recall",
        RECALL_REWRITING,
        RECALL_RERANKING,
        os.path.join(results_dir, "reranking_recall.png"),
    )
    plot_metric(
        "nDCG",
        NDCG_REWRITING,
        NDCG_RERANKING,
        os.path.join(results_dir, "reranking_ndcg.png"),
    )

    print("Generated: pipelines/reranking/results/reranking_recall.png")
    print("Generated: pipelines/reranking/results/reranking_ndcg.png")


if __name__ == "__main__":
    main()
