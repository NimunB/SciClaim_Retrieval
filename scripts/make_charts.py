# Draw the result charts from the saved runs, so they always match the numbers in the table.
# Usage:  uv run python scripts/make_charts.py     writes PNG files to results/charts/
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "results" / "runs"
TRAINING_DIR = REPO_ROOT / "results" / "training"
TUNING_DIR = REPO_ROOT / "results" / "tuning"
CHARTS_DIR = REPO_ROOT / "results" / "charts"

# Series colours in a fixed order that stays distinguishable for colour-blind readers
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#7b61c9"
SERIES_COLOURS = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

# Chart 1: one bar per retrieval method, coloured by family
RETRIEVAL_ROWS = [
    ("bm25", "BM25 (keyword)", "Keyword"),
    ("dense_scibert", "SciBERT", "Embedding"),
    ("dense_multiqa_minilm", "MultiQA-MiniLM", "Embedding"),
    ("dense_pubmedbert", "PubMedBERT", "Embedding"),
    ("dense_minilm", "MiniLM", "Embedding"),
    ("dense_mpnet", "MPNet", "Embedding"),
    ("dense_mpnet_ft", "MPNet, fine-tuned", "Embedding"),
    ("hybrid_minilm", "BM25 + MiniLM", "Hybrid"),
    ("hybrid_mpnet", "BM25 + MPNet", "Hybrid"),
    ("hybrid_mpnet_rrf", "BM25 + MPNet (rank fusion)", "Hybrid"),
    ("hybrid_mpnet_ft", "BM25 + MPNet, fine-tuned", "Hybrid"),
]
FAMILY_COLOURS = {"Keyword": BLUE, "Embedding": ORANGE, "Hybrid": AQUA}

# Chart 2: the same retriever with each reranker
RERANKER_ROWS = [
    ("hybrid_mpnet_ft", "No reranker"),
    ("hybrid_mpnet_ft_rerank_minilm", "MiniLM (MS MARCO), off the shelf"),
    ("hybrid_mpnet_ft_rerank_bge_base", "BGE base, off the shelf"),
    ("hybrid_mpnet_ft_rerank_bge_large", "BGE large, off the shelf"),
    ("hybrid_mpnet_ft_rerank_bge_ft", "BGE large, fine-tuned"),
]

# Charts 5 and 6 plot a score at each cutoff k, the form the original README and notebook used
CUTOFFS = [1, 3, 5, 10, 20]
RERANK_CUTOFFS = [1, 3, 5]
# The five methods the coursework charted, so the new chart reads like the old one
CURVE_ROWS = [
    ("bm25", "BM25"),
    ("dense_minilm", "Dense MiniLM"),
    ("dense_mpnet_ft", "Dense MPNet, fine-tuned"),
    ("hybrid_minilm", "Hybrid MiniLM"),
    ("hybrid_mpnet_ft", "Hybrid MPNet, fine-tuned"),
]

# Quality against time: the retrieval stack built up one stage at a time
LATENCY_ROWS = [
    ("bm25", "BM25"),
    ("dense_mpnet_ft", "Dense"),
    ("hybrid_mpnet_ft", "Hybrid"),
    ("hybrid_mpnet_ft_rerank_minilm", "Hybrid + MiniLM reranker"),
    ("hybrid_mpnet_ft_rerank_bge_base", "Hybrid + BGE base"),
    ("hybrid_mpnet_ft_rerank_bge_large", "Hybrid + BGE large"),
    ("hybrid_mpnet_ft_rerank_bge_ft", "Hybrid + BGE large, fine-tuned"),
]
VERDICT_LABELS = [("SUPPORTS", "Supports"), ("REFUTES", "Refutes"), ("NOT_ENOUGH_INFO", "Not enough info"), ("UNKNOWN", "Unparseable")]

# Chart 3: each retriever without and with query rewriting
REWRITE_ROWS = [
    ("BM25 (keyword)", "bm25", "bm25_rewrite_detailed"),
    ("SciBERT", "dense_scibert", "dense_scibert_rewrite_detailed"),
    ("MultiQA-MiniLM", "dense_multiqa_minilm", "dense_multiqa_minilm_rewrite_detailed"),
    ("PubMedBERT", "dense_pubmedbert", "dense_pubmedbert_rewrite_detailed"),
    ("MiniLM", "dense_minilm", "dense_minilm_rewrite_detailed"),
    ("MPNet", "dense_mpnet", "dense_mpnet_rewrite_detailed"),
    ("BM25 + MPNet", "hybrid_mpnet", "hybrid_mpnet_rewrite_detailed"),
]

# Chart 4: verdict accuracy per class for each generation run
VERDICT_RUNS = [
    ("gen_qwen", "Qwen"),
    ("gen_qwen_no_rerank", "Qwen, no reranker"),
    ("gen_qwen_span", "Qwen + extracted evidence"),
    ("gen_llama", "Llama"),
    ("gen_llama_span", "Llama + extracted evidence"),
    ("gen_default", "Default: Qwen + extracted evidence, no reranker"),
]
VERDICT_CLASSES = [("Overall", None), ("Supports", "SUPPORTS"), ("Refutes", "REFUTES"), ("Not enough info", "NOT_ENOUGH_INFO")]


# Load every saved test-split run as {name: metrics}
def load_runs(runs_dir: Path = RUNS_DIR) -> dict:
    runs = {}
    for path in runs_dir.glob("*/metrics.json"):
        metrics = json.loads(path.read_text())
        if metrics["split"] == "test":
            runs[metrics["name"]] = metrics
    return runs


# One bar: label, value, and how far the confidence interval extends each side
def bar_point(run: dict, metric: str, label: str) -> dict:
    m = run["ranking"][metric]
    return {"label": label, "value": m["mean"], "err_low": m["mean"] - m["ci_low"], "err_high": m["ci_high"] - m["mean"]}


# Rows for the retrieval chart; runs that have not been produced yet are left out
def retrieval_data(runs: dict) -> list:
    return [{**bar_point(runs[name], "nDCG@10", label), "family": family} for name, label, family in RETRIEVAL_ROWS if name in runs]


def reranker_data(runs: dict) -> list:
    return [bar_point(runs[name], "nDCG@3", label) for name, label in RERANKER_ROWS if name in runs]


# A retriever appears only when both its runs exist, so every pair is complete
def rewrite_data(runs: dict) -> list:
    rows = []
    for label, without, with_rw in REWRITE_ROWS:
        if without in runs and with_rw in runs:
            rows.append({"label": label, "without": bar_point(runs[without], "nDCG@10", label), "with": bar_point(runs[with_rw], "nDCG@10", label)})
    return rows


def verdict_data(runs: dict) -> list:
    series = []
    for name, label in VERDICT_RUNS:
        if name in runs and "verdict" in runs[name]:
            v = runs[name]["verdict"]
            values = [v["accuracy"] if key is None else v["per_class_accuracy"][key] for _, key in VERDICT_CLASSES]
            series.append({"label": label, "values": values})
    return series


# One line per run: its nDCG and Recall at each cutoff
def curve_data(runs: dict, rows: list, cutoffs: list) -> list:
    series = []
    for name, label in rows:
        if name in runs:
            ranking = runs[name]["ranking"]
            series.append({"label": label, "nDCG": [ranking[f"nDCG@{k}"]["mean"] for k in cutoffs], "Recall": [ranking[f"Recall@{k}"]["mean"] for k in cutoffs]})
    return series


# One point per run: seconds per claim and the quality of its top three results
def latency_data(runs: dict) -> list:
    return [{"label": label, "seconds": runs[name]["latency_seconds"]["mean"], "quality": runs[name]["ranking"]["nDCG@3"]["mean"]} for name, label in LATENCY_ROWS if name in runs]


# For each verdict run: counts of (true label, answered label), as rows of the true label
def confusion_data(runs: dict) -> list:
    panels = []
    for name, label in VERDICT_RUNS:
        confusion = runs.get(name, {}).get("verdict", {}).get("confusion")
        if confusion:
            rows = [[confusion[gold][answered] for answered, _ in VERDICT_LABELS] for gold, _ in VERDICT_LABELS[:3]]
            panels.append({"label": label, "rows": rows})
    return panels


# Loss over training and the held-out score after each epoch, for every saved training run
def training_data(training_dir: Path = TRAINING_DIR) -> list:
    panels = []
    for path in sorted(training_dir.glob("*/training.json")):
        record = json.loads(path.read_text())
        # The two trainers log slightly differently; read whichever fields are present
        epochs = record.get("dev_per_epoch") or record.get("per_epoch") or []
        metric = "nDCG@10" if "dev_per_epoch" in record else "dev_ndcg@3"
        before = (record.get("dev_before") or {}).get("nDCG@10") if "dev_per_epoch" in record else record.get("dev_ndcg@3_before")
        held_out = [e[metric] for e in epochs if metric in e]
        panels.append({
            "name": path.parent.name,
            "loss": [entry["loss"] for entry in record.get("loss_log", [])],
            # Epoch 0 is the model before any training
            "held_out": ([before] if before is not None and held_out else []) + held_out,
            "metric": "nDCG@10" if metric == "nDCG@10" else "nDCG@3",
        })
    return panels


# Held-out score at each fusion weight, plus the rank-fusion score, for every saved sweep
def fusion_data(tuning_dir: Path = TUNING_DIR) -> list:
    panels = []
    for path in sorted(tuning_dir.glob("fusion__*.json")):
        record = json.loads(path.read_text())
        weighted = sorted((float(key.split("=")[1]), value["nDCG@10"]) for key, value in record["results"].items() if key.startswith("weighted"))
        panels.append({
            "model": record["dense_model"].split("/")[-1],
            "n": record["n_queries"],
            "alphas": [a for a, _ in weighted],
            "scores": [v for _, v in weighted],
            "rrf": record["results"].get("rrf", {}).get("nDCG@10"),
        })
    return panels


# Shared look: no box, faint vertical gridlines behind the bars, dark text
def style_axes(ax, title: str, xlabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=TEXT, pad=14)
    ax.set_xlabel(xlabel, fontsize=10, color=MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", colors=MUTED, length=0, labelsize=10)
    for tick in ax.get_yticklabels():
        tick.set_color(TEXT)


# Write the value just past the end of the bar's confidence interval
def label_bar(ax, y: float, point: dict) -> None:
    ax.text(point["value"] + point["err_high"] + 0.008, y, f"{point['value']:.3f}", va="center", ha="left", fontsize=9, color=TEXT)


# Horizontal bars with confidence-interval whiskers, one colour per bar
def draw_bars(ax, points: list, colours: list, height: float = 0.55) -> None:
    for y, (point, colour) in enumerate(zip(points, colours)):
        ax.barh(y, point["value"], height=height, color=colour, xerr=[[point["err_low"]], [point["err_high"]]], error_kw={"ecolor": TEXT, "elinewidth": 1, "capsize": 2})
        label_bar(ax, y, point)
    ax.set_yticks(range(len(points)))
    ax.set_yticklabels([p["label"] for p in points])
    # The first row goes at the top
    ax.invert_yaxis()
    # Bars start at zero so their lengths can be compared honestly
    ax.set_xlim(0, 1.0)


# Put the legend under the x-axis label, where it cannot cover a bar or its value
def legend_below(fig, ax, handles: list) -> None:
    # The gap is fixed in inches, so it looks the same on charts of any height
    axes_height = ax.get_position().height * fig.get_figheight()
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.6 / axes_height), ncol=len(handles) if len(handles) <= 3 else 2, frameon=False, fontsize=10)


def chart_retrieval(plt, rows: list, n: int, out: Path) -> None:
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.6))
    draw_bars(ax, rows, [FAMILY_COLOURS[r["family"]] for r in rows])
    style_axes(ax, "Retrieval quality by method", f"nDCG@10 on {n} test claims (whiskers: 95% confidence interval)")
    families = [f for f in FAMILY_COLOURS if any(r["family"] == f for r in rows)]
    legend_below(fig, ax, [Patch(color=FAMILY_COLOURS[f], label=f) for f in families])
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_rerankers(plt, rows: list, n: int, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.6))
    # One measure, one series: a single colour and no legend
    draw_bars(ax, rows, [BLUE] * len(rows))
    style_axes(ax, "Effect of the reranker on the top results", f"nDCG@3 on {n} test claims (whiskers: 95% confidence interval)")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_rewriting(plt, rows: list, n: int, out: Path) -> None:
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(9, 0.62 * len(rows) + 1.6))
    height = 0.34
    for i, row in enumerate(rows):
        # The pair sits either side of the row's centre, with a small gap between the two bars
        for offset, key, colour in ((-height / 2 - 0.02, "without", BLUE), (height / 2 + 0.02, "with", ORANGE)):
            point = row[key]
            ax.barh(i + offset, point["value"], height=height, color=colour, xerr=[[point["err_low"]], [point["err_high"]]], error_kw={"ecolor": TEXT, "elinewidth": 1, "capsize": 2})
            label_bar(ax, i + offset, point)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["label"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    style_axes(ax, "Does rewriting the claim help retrieval?", f"nDCG@10 on {n} test claims (whiskers: 95% confidence interval)")
    legend_below(fig, ax, [Patch(color=BLUE, label="Original claim"), Patch(color=ORANGE, label="Rewritten query")])
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# Heights for the end-of-line labels: each at its line's final value, moved apart where two would overlap
def spread_labels(values: list, min_gap: float) -> list:
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = list(values)
    for prev, cur in zip(order, order[1:]):
        placed[cur] = max(placed[cur], placed[prev] + min_gap)
    return placed


# Two panels side by side, nDCG@k and Recall@k, with one line per run
def chart_curves(plt, series: list, cutoffs: list, title: str, n: int, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True)
    for ax, metric in zip(axes, ("nDCG", "Recall")):
        for entry, colour in zip(series, SERIES_COLOURS):
            # Evenly spaced positions, so k=1, 3, 5 are not squeezed together by k=20
            ax.plot(range(len(cutoffs)), entry[metric], color=colour, linewidth=2, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.5, label=entry["label"])
        # The final value is written at the end of each line; labels that would overlap are moved apart
        low, high = ax.get_ylim()
        finals = [entry[metric][-1] for entry in series]
        for value, y in zip(finals, spread_labels(finals, 0.055 * (high - low))):
            ax.annotate(f"{value:.3f}", (len(cutoffs) - 1, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT)
        ax.set_ylim(low, high)
        ax.set_title(f"{metric}@k", loc="left", fontsize=11, color=TEXT)
        ax.set_xticks(range(len(cutoffs)))
        ax.set_xticklabels([str(k) for k in cutoffs])
        ax.set_xlabel("k (number of top results counted)", fontsize=10, color=MUTED)
        ax.set_xlim(-0.2, len(cutoffs) - 0.4)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.yaxis.grid(True, color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", colors=MUTED, length=0, labelsize=10)
    fig.suptitle(f"{title} ({n} test claims)", x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    # One shared legend under both panels
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(series), frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# Light look shared by the line and scatter charts: two faint axes and horizontal gridlines
def style_plain(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", colors=MUTED, length=0, labelsize=10)


# Each stage of the pipeline as a point: what it costs in time and what it buys in quality
def chart_latency(plt, points: list, n: int, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter([p["seconds"] for p in points], [p["quality"] for p in points], s=70, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    # Points in the slower half are labelled to their left, so no label runs past the right edge
    middle = (min(p["seconds"] for p in points) * max(p["seconds"] for p in points)) ** 0.5
    for p in points:
        on_right = p["seconds"] > middle
        ax.annotate(p["label"], (p["seconds"], p["quality"]), xytext=(-8 if on_right else 8, 6), textcoords="offset points", ha="right" if on_right else "left", fontsize=9, color=TEXT)
    # Stages differ in time by orders of magnitude, so the time axis is logarithmic
    ax.set_xscale("log")
    ax.set_xlabel("Seconds per claim (log scale)", fontsize=10, color=MUTED)
    ax.set_ylabel("nDCG@3", fontsize=10, color=MUTED)
    ax.set_title(f"Quality against time per claim ({n} test claims)", loc="left", fontsize=13, fontweight="bold", color=TEXT, pad=14)
    style_plain(ax)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# One grid per verdict run: each row is a true label, each cell the share of that row
def chart_confusion(plt, panels: list, n: int, out: Path) -> None:
    from matplotlib.colors import LinearSegmentedColormap

    # One hue from light to dark: darker means a larger share
    cmap = LinearSegmentedColormap.from_list("blues", ["#f2f7fd", BLUE, "#0f3d75"])
    # At most three grids per row, so the cells stay readable at page width
    cols = min(3, len(panels))
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.6 * rows), squeeze=False)
    flat = [ax for row in axes for ax in row]
    # Grid positions left over in the last row stay blank
    for ax in flat[len(panels):]:
        ax.axis("off")
    for ax, panel in zip(flat, panels):
        shares = [[c / max(1, sum(row)) for c in row] for row in panel["rows"]]
        ax.imshow(shares, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i, row in enumerate(panel["rows"]):
            for j, count in enumerate(row):
                # White text on dark cells, dark text on light cells
                ax.text(j, i, f"{shares[i][j]:.0%}\n({count})", ha="center", va="center", fontsize=9, color="white" if shares[i][j] > 0.55 else TEXT)
        ax.set_xticks(range(len(VERDICT_LABELS)))
        ax.set_xticklabels([label for _, label in VERDICT_LABELS], fontsize=9, rotation=20, ha="right")
        ax.set_yticks(range(3))
        ax.set_yticklabels([label for _, label in VERDICT_LABELS[:3]], fontsize=9)
        ax.set_title(panel["label"], loc="left", fontsize=11, color=TEXT)
        ax.set_xlabel("Model answered", fontsize=9, color=MUTED)
        ax.tick_params(length=0, colors=TEXT)
        for side in ax.spines.values():
            side.set_visible(False)
    for row in axes:
        row[0].set_ylabel("True label", fontsize=9, color=MUTED)
    fig.suptitle(f"What the model answered, by true label ({n} test claims)", x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.25 / fig.get_figheight()))
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# One row per training run: loss on the left, held-out score per epoch on the right
def chart_training(plt, panels: list, out: Path) -> None:
    fig, axes = plt.subplots(len(panels), 2, figsize=(11, 3.2 * len(panels)), squeeze=False)
    for (loss_ax, score_ax), panel in zip(axes, panels):
        loss_ax.plot(range(1, len(panel["loss"]) + 1), panel["loss"], color=BLUE, linewidth=2)
        loss_ax.set_title(f"{panel['name']}: training loss", loc="left", fontsize=11, color=TEXT)
        loss_ax.set_xlabel("Logging step", fontsize=9, color=MUTED)
        style_plain(loss_ax)
        if panel["held_out"]:
            epochs = range(len(panel["held_out"]))
            score_ax.plot(epochs, panel["held_out"], color=ORANGE, linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
            for epoch, value in zip(epochs, panel["held_out"]):
                score_ax.annotate(f"{value:.3f}", (epoch, value), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=TEXT)
            score_ax.set_xticks(list(epochs))
            score_ax.set_xticklabels(["before"] + [f"epoch {e}" for e in list(epochs)[1:]])
            score_ax.margins(y=0.25)
            score_ax.set_title(f"Held-out {panel['metric']} (162 training claims set aside)", loc="left", fontsize=11, color=TEXT)
        else:
            # Final models are trained on every claim, so there is nothing held out to score
            score_ax.text(0.5, 0.5, "Trained on all claims:\nno held-out score", ha="center", va="center", fontsize=10, color=MUTED, transform=score_ax.transAxes)
            score_ax.set_xticks([])
            score_ax.set_yticks([])
        style_plain(score_ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# Held-out score as the weight moves from all-embedding (0) to all-keyword (1)
def chart_fusion(plt, panels: list, out: Path) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.2), squeeze=False)
    for ax, panel in zip(axes[0], panels):
        ax.plot(panel["alphas"], panel["scores"], color=BLUE, linewidth=2, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.5)
        best = max(range(len(panel["scores"])), key=lambda i: panel["scores"][i])
        ax.annotate(f"best: {panel['scores'][best]:.3f} at {panel['alphas'][best]:.1f}", (panel["alphas"][best], panel["scores"][best]), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9, color=TEXT)
        if panel["rrf"] is not None:
            # Rank fusion has no weight to tune, so it is drawn as a reference level
            ax.axhline(panel["rrf"], color=MUTED, linewidth=1)
            # The label goes at the end where the curve is further from the reference line, so the two do not collide
            at_left = abs(panel["scores"][0] - panel["rrf"]) >= abs(panel["scores"][-1] - panel["rrf"])
            ax.annotate(f"rank fusion: {panel['rrf']:.3f}", (panel["alphas"][0] if at_left else panel["alphas"][-1], panel["rrf"]), xytext=(2 if at_left else -2, 4), textcoords="offset points", ha="left" if at_left else "right", fontsize=9, color=MUTED)
        ax.set_xlabel("Weight on keyword search (0 = embeddings only, 1 = keyword only)", fontsize=9, color=MUTED)
        ax.set_ylabel("Held-out nDCG@10", fontsize=9, color=MUTED)
        ax.set_title(f"Fusion weight, BM25 + {panel['model']} ({panel['n']} held-out claims)", loc="left", fontsize=11, color=TEXT)
        ax.margins(y=0.2)
        style_plain(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_verdicts(plt, series: list, n: int, out: Path) -> None:
    from matplotlib.patches import Patch

    colours = SERIES_COLOURS
    fig, ax = plt.subplots(figsize=(9, 0.3 * len(series) * len(VERDICT_CLASSES) + 1.8))
    height = 0.8 / len(series)
    for s, entry in enumerate(series):
        for c, value in enumerate(entry["values"]):
            # Each class is a group; each run is one bar within it
            y = c + (s - (len(series) - 1) / 2) * height
            ax.barh(y, value, height=height * 0.88, color=colours[s])
            ax.text(value + 0.008, y, f"{value:.2f}", va="center", ha="left", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(VERDICT_CLASSES)))
    ax.set_yticklabels([label for label, _ in VERDICT_CLASSES])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    style_axes(ax, "Verdict accuracy by class", f"Share of correct verdicts on {n} test claims")
    legend_below(fig, ax, [Patch(color=colours[s], label=e["label"]) for s, e in enumerate(series)])
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    # A non-interactive backend, so this works on a machine with no display
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = load_runs()
    if not runs:
        raise SystemExit(f"No saved test runs found in {RUNS_DIR}")
    n = next(iter(runs.values()))["n_queries"]
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    # Charts built from training records and tuning sweeps, drawn when those files exist
    extra_jobs = [
        ("latency.png", latency_data(runs), 2, lambda data, out: chart_latency(plt, data, n, out)),
        ("confusion.png", confusion_data(runs), 1, lambda data, out: chart_confusion(plt, data, n, out)),
        ("training.png", training_data(), 1, lambda data, out: chart_training(plt, data, out)),
        ("fusion.png", fusion_data(), 1, lambda data, out: chart_fusion(plt, data, out)),
    ]
    for filename, data, minimum, draw in extra_jobs:
        if len(data) < minimum:
            print(f"Skipped {filename}: not enough saved results yet")
            continue
        draw(data, CHARTS_DIR / filename)
        print(f"Wrote {CHARTS_DIR / filename}")
    # Each chart is drawn only if at least two of its runs exist
    jobs = [
        ("retrieval.png", retrieval_data(runs), chart_retrieval),
        ("rerankers.png", reranker_data(runs), chart_rerankers),
        ("rewriting.png", rewrite_data(runs), chart_rewriting),
        ("verdicts.png", verdict_data(runs), chart_verdicts),
    ]
    # The cutoff charts take extra arguments, so they are listed separately
    curve_jobs = [
        ("retrieval_by_cutoff.png", curve_data(runs, CURVE_ROWS, CUTOFFS), CUTOFFS, "Retrieval quality at each cutoff"),
        ("rerankers_by_cutoff.png", curve_data(runs, RERANKER_ROWS, RERANK_CUTOFFS), RERANK_CUTOFFS, "Reranking: quality of the top results"),
    ]
    for filename, series, cutoffs, title in curve_jobs:
        if len(series) < 2:
            print(f"Skipped {filename}: not enough saved runs yet")
            continue
        chart_curves(plt, series, cutoffs, title, n, CHARTS_DIR / filename)
        print(f"Wrote {CHARTS_DIR / filename}")
    for filename, data, draw in jobs:
        if len(data) < (1 if filename == "verdicts.png" else 2):
            print(f"Skipped {filename}: not enough saved runs yet")
            continue
        draw(plt, data, n, CHARTS_DIR / filename)
        print(f"Wrote {CHARTS_DIR / filename}")


if __name__ == "__main__":
    main()
