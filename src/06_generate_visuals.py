import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROC_DIR = os.path.join("data", "processed")
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.linewidth"] = 0.8


def generate_all_charts():
    print("Generating executive summary charts...")

    # --- Chart 1: Overdue SLA Rate by Garment Department ---
    dept_df = pd.read_csv(os.path.join(OUT_DIR, "ops_department_summary.csv")).sort_values(
        "overdue_rate_pct", ascending=True
    )

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    colors = ["#4A90E2" if x < 21.0 else "#D9534F" for x in dept_df["overdue_rate_pct"]]
    bars = ax.barh(dept_df["department"], dept_df["overdue_rate_pct"], color=colors, height=0.58)
    ax.set_xlabel("Overdue Submissions (%)", fontsize=10, fontweight="bold")
    ax.set_title("Garment Sample Turnaround Bottlenecks by Department", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlim(0, 26)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.4, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_department_overdue_rates.png"))
    plt.close()

    # --- Chart 2: Feedback Quality Tier Breakdown by Media Type ---
    scored_df = pd.read_csv(os.path.join(PROC_DIR, "scored_assignments.csv"))
    ct = pd.crosstab(scored_df["media_type"], scored_df["quality_tier"], normalize="index") * 100
    ct = ct[["High Quality", "Needs Review", "Reject / Low Quality"]]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    ct.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=["#2E8B57", "#F0AD4E", "#D9534F"],
        width=0.55,
    )
    ax.set_ylabel("Share of Submissions (%)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Submission Media Type", fontsize=10, fontweight="bold")
    ax.set_title("Feedback Quality Distribution Across Multimodal Channels", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylim(0, 108)
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Quality Tier", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_quality_by_media_type.png"))
    plt.close()

    # --- Chart 3: ML Tool Evaluation Benchmark ---
    ml_df = pd.read_csv(os.path.join(OUT_DIR, "ml_benchmark_comparison.csv"))
    metrics = ["accuracy", "weighted_precision", "weighted_recall", "weighted_f1"]
    labels = ["Accuracy", "Precision", "Recall", "Weighted F1"]

    rule_vals = [ml_df.loc[0, m] * 100 for m in metrics]
    ml_vals = [ml_df.loc[1, m] * 100 for m in metrics]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    b1 = ax.bar(x - width / 2, rule_vals, width, label="Rule-Based Domain Lexicon", color="#8C9BA5")
    b2 = ax.bar(x + width / 2, ml_vals, width, label="TF-IDF + Logistic Regression", color="#2B5C8F")

    ax.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
    ax.set_title("Feedback Sentiment Classification: Rule-Based vs. Supervised ML", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(75, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bars_group in (b1, b2):
        for bar in bars_group:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}%", ha="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_ml_benchmark_comparison.png"))
    plt.close()

    print("Saved 3 charts to 'outputs/':")
    print(" - 01_department_overdue_rates.png")
    print(" - 02_quality_by_media_type.png")
    print(" - 03_ml_benchmark_comparison.png")


if __name__ == "__main__":
    generate_all_charts()