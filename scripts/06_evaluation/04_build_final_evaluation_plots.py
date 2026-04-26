from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main():
    project_root = Path(__file__).resolve().parents[2]
    eval_dir = project_root / "data" / "results" / "final_evaluation"
    plots_dir = eval_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = eval_dir / "final_model_comparison_table.csv"
    cm_path = eval_dir / "confusion_matrix_summary.csv"
    per_site_path = eval_dir / "per_site_evaluation.csv"
    risk_path = eval_dir / "risk_bucket_summary.csv"
    score_path = eval_dir / "final_test_predictions_with_scores.csv"

    comparison_df = pd.read_csv(comparison_path)
    cm_df = pd.read_csv(cm_path)
    per_site_df = pd.read_csv(per_site_path)
    risk_df = pd.read_csv(risk_path)
    score_df = pd.read_csv(score_path)

    # -----------------------------
    # 1) Model comparison bar chart
    # -----------------------------
    metrics_long = comparison_df.melt(
        id_vars=["model_name"],
        value_vars=["test_precision", "test_recall", "test_f1", "test_pr_auc", "test_roc_auc"],
        var_name="metric",
        value_name="value",
    )

    metric_order = ["test_precision", "test_recall", "test_f1", "test_pr_auc", "test_roc_auc"]
    model_order = comparison_df["model_name"].tolist()

    fig, ax = plt.subplots(figsize=(12, 6))
    width = 0.25
    x = range(len(metric_order))

    for i, model_name in enumerate(model_order):
        vals = [
            metrics_long[
                (metrics_long["model_name"] == model_name) &
                (metrics_long["metric"] == metric)
            ]["value"].iloc[0]
            for metric in metric_order
        ]
        offsets = [j + (i - 1) * width for j in x]
        ax.bar(offsets, vals, width=width, label=model_name)

    ax.set_xticks(list(x))
    ax.set_xticklabels(["Precision", "Recall", "F1", "PR-AUC", "ROC-AUC"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Final Model Comparison on Test Set")
    ax.set_ylabel("Score")
    ax.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "01_model_comparison_metrics.png", dpi=200)
    plt.close()

    # -----------------------------
    # 2) Confusion matrix plot
    # -----------------------------
    tn = int(cm_df.loc[0, "tn"])
    fp = int(cm_df.loc[0, "fp"])
    fn = int(cm_df.loc[0, "fn"])
    tp = int(cm_df.loc[0, "tp"])

    cm_matrix = [[tn, fp], [fn, tp]]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm_matrix)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted 0", "Predicted 1"])
    ax.set_yticklabels(["Actual 0", "Actual 1"])
    ax.set_title("Confusion Matrix - Final Ensemble")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm_matrix[i][j]:,}", ha="center", va="center")

    plt.tight_layout()
    plt.savefig(plots_dir / "02_confusion_matrix.png", dpi=200)
    plt.close()

    # -----------------------------
    # 3) Top sites by F1
    # -----------------------------
    top_sites = per_site_df.sort_values("f1", ascending=False).head(10).copy()
    top_sites["site_id"] = top_sites["site_id"].astype(str)
    top_sites["state"] = top_sites["state"].astype(str)
    labels = top_sites["site_id"] + " | " + top_sites["state"]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(labels, top_sites["f1"])
    ax.set_title("Top 10 Sites by F1 Score")
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(plots_dir / "03_top_sites_by_f1.png", dpi=200)
    plt.close()

    # -----------------------------
    # 4) Risk bucket distribution
    # -----------------------------
    risk_order = ["low", "moderate", "high", "critical"]
    risk_df["risk_bucket"] = pd.Categorical(risk_df["risk_bucket"], categories=risk_order, ordered=True)
    risk_df = risk_df.sort_values("risk_bucket")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(risk_df["risk_bucket"].astype(str), risk_df["rows"])
    ax.set_title("Risk Bucket Distribution")
    ax.set_ylabel("Number of Rows")
    plt.tight_layout()
    plt.savefig(plots_dir / "04_risk_bucket_distribution.png", dpi=200)
    plt.close()

    # -----------------------------
    # 5) Score distribution with threshold
    # -----------------------------
    threshold = 0.805

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(score_df["ensemble_score"], bins=50)
    ax.axvline(threshold, linestyle="--", label=f"Threshold = {threshold}")
    ax.set_title("Final Ensemble Score Distribution")
    ax.set_xlabel("Ensemble Score")
    ax.set_ylabel("Frequency")
    ax.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "05_score_distribution_with_threshold.png", dpi=200)
    plt.close()

    print("✅ Final evaluation plots built successfully.")
    print(f"Saved plots directory: {plots_dir}")
    print("\nGenerated files:")
    for p in sorted(plots_dir.glob("*.png")):
        print(p.name)


if __name__ == "__main__":
    main()