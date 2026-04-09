import os

import matplotlib

# Use a non-interactive backend so this works in headless environments.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Rewriting pipeline results (solid lines)
RECALL_REWRITING = {
    "BM25 Rewriting":    [0.5382, 0.6984, 0.7426],
    "Dense Rewriting":   [None, None, None],  # TODO: fill in after running dense_rewriting.py
    "Hybrid Rewriting":  [0.5832, 0.7433, 0.7814],
}

NDCG_REWRITING = {
    "BM25 Rewriting":    [0.5600, 0.6403, 0.6586],
    "Dense Rewriting":   [None, None, None],  # TODO: fill in after running dense_rewriting.py
    "Hybrid Rewriting":  [0.6067, 0.6913, 0.7070],
}

# Baseline retrieval results (dotted lines, same colors)
RECALL_RETRIEVAL = {
    "BM25 Retrieval":    [0.5371, 0.7059, 0.7426],
    "Dense Retrieval":   [0.4890, 0.6587, 0.7313],
    "Hybrid Retrieval":  [0.5757, 0.7299, 0.7787],
}

NDCG_RETRIEVAL = {
    "BM25 Retrieval":    [0.5533, 0.6432, 0.6573],
    "Dense Retrieval":   [0.5100, 0.5993, 0.6298],
    "Hybrid Retrieval":  [0.5967, 0.6783, 0.6987],
}

COLORS = {
    "BM25":   "#d62728",
    "Dense":  "#1f77b4",
    "Hybrid": "#2ca02c",
}

X_LABELS = ["@1", "@3", "@5"]


def plot_metric(metric_name, rewriting_values, retrieval_values, output_path):
    plt.figure(figsize=(8, 5))

    pairs = [
        ("BM25 Rewriting",   "BM25 Retrieval",   "BM25"),
        ("Dense Rewriting",  "Dense Retrieval",  "Dense"),
        ("Hybrid Rewriting", "Hybrid Retrieval", "Hybrid"),
    ]

    for rewrite_key, retrieval_key, color_key in pairs:
        color = COLORS[color_key]
        rw_vals = rewriting_values[rewrite_key]
        rt_vals = retrieval_values[retrieval_key]

        # Skip rewriting line if results are missing
        if any(v is None for v in rw_vals):
            plt.plot([], [], color=color, linewidth=2.2,
                     label=f"{rewrite_key} (pending)")
        else:
            plt.plot(X_LABELS, rw_vals, marker="o", linewidth=2.2,
                     color=color, label=rewrite_key)

        # Dotted baseline retrieval line (same color)
        plt.plot(X_LABELS, rt_vals, marker="o", linewidth=1.8,
                 linestyle="--", color=color, alpha=0.6, label=retrieval_key)

    y_max = 0.85 if metric_name == "Recall" else 0.75
    plt.title(f"{metric_name}: Rewriting vs Retrieval Baseline")
    plt.xlabel("Cutoff")
    plt.ylabel("Score")
    plt.ylim(0.45, y_max)
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(title="Pipeline", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    results_dir = os.path.dirname(os.path.abspath(__file__))

    plot_metric(
        "Recall",
        RECALL_REWRITING,
        RECALL_RETRIEVAL,
        os.path.join(results_dir, "rewriting_recall.png"),
    )
    plot_metric(
        "nDCG",
        NDCG_REWRITING,
        NDCG_RETRIEVAL,
        os.path.join(results_dir, "rewriting_ndcg.png"),
    )

    print("Generated: pipelines/rewriting/results/rewriting_recall.png")
    print("Generated: pipelines/rewriting/results/rewriting_ndcg.png")


if __name__ == "__main__":
    main()
