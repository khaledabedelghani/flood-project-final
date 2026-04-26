from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main():
    project_root = Path(__file__).resolve().parents[2]
    monitoring_dir = project_root / "data" / "results" / "monitoring"
    plots_dir = monitoring_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    summary_path = monitoring_dir / "monitoring_summary.csv"
    risk_path = monitoring_dir / "monitoring_risk_bucket_summary.csv"
    site_path = monitoring_dir / "monitoring_site_alert_summary.csv"
    score_dist_path = monitoring_dir / "monitoring_score_distribution_summary.csv"
    deployment_preds_path = project_root / "data" / "results" / "deployment_outputs" / "final_ensemble_predictions.csv"

    summary_df = pd.read_csv(summary_path)
    risk_df = pd.read_csv(risk_path)
    site_df = pd.read_csv(site_path)
    score_dist_df = pd.read_csv(score_dist_path)
    preds_df = pd.read_csv(deployment_preds_path)

    # -----------------------------
    # 1) Prediction distribution
    # -----------------------------
    pred_counts = preds_df["prediction"].value_counts(dropna=False).sort_index()

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(pred_counts.index.astype(str), pred_counts.values)
    ax.set_title("Prediction Distribution")
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(plots_dir / "01_prediction_distribution.png", dpi=200)
    plt.close()

    # -----------------------------
    # 2) Risk bucket distribution
    # -----------------------------
    risk_order = ["low", "moderate", "high", "critical"]
    risk_df["risk_bucket"] = pd.Categorical(risk_df["risk_bucket"], categories=risk_order, ordered=True)
    risk_df = risk_df.sort_values("risk_bucket")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(risk_df["risk_bucket"].astype(str), risk_df["rows"])
    ax.set_title("Monitoring Risk Bucket Distribution")
    ax.set_xlabel("Risk Bucket")
    ax.set_ylabel("Rows")
    plt.tight_layout()
    plt.savefig(plots_dir / "02_risk_bucket_distribution.png", dpi=200)
    plt.close()

    # -----------------------------
    # 3) Top sites by predicted positives
    # -----------------------------
    top_pred_sites = site_df.sort_values("predicted_positives", ascending=False).head(10).copy()
    top_pred_sites["site_id"] = top_pred_sites["site_id"].astype(str)
    top_pred_sites["state"] = top_pred_sites["state"].astype(str)
    labels_pred = top_pred_sites["site_id"] + " | " + top_pred_sites["state"]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(labels_pred, top_pred_sites["predicted_positives"])
    ax.set_title("Top 10 Sites by Predicted Positives")
    ax.set_xlabel("Site")
    ax.set_ylabel("Predicted Positives")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(plots_dir / "03_top_sites_by_predicted_positives.png", dpi=200)
    plt.close()

    # -----------------------------
    # 4) Top sites by critical rows
    # -----------------------------
    top_critical_sites = site_df.sort_values("critical_rows", ascending=False).head(10).copy()
    top_critical_sites["site_id"] = top_critical_sites["site_id"].astype(str)
    top_critical_sites["state"] = top_critical_sites["state"].astype(str)
    labels_critical = top_critical_sites["site_id"] + " | " + top_critical_sites["state"]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(labels_critical, top_critical_sites["critical_rows"])
    ax.set_title("Top 10 Sites by Critical Rows")
    ax.set_xlabel("Site")
    ax.set_ylabel("Critical Rows")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(plots_dir / "04_top_sites_by_critical_rows.png", dpi=200)
    plt.close()

    # -----------------------------
    # 5) Score distribution
    # -----------------------------
    threshold = float(summary_df.loc[0, "decision_threshold"])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(preds_df["ensemble_score"], bins=50)
    ax.axvline(threshold, linestyle="--", label=f"Threshold = {threshold}")
    ax.set_title("Monitoring Ensemble Score Distribution")
    ax.set_xlabel("Ensemble Score")
    ax.set_ylabel("Frequency")
    ax.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "05_score_distribution_monitoring.png", dpi=200)
    plt.close()

    print("✅ Monitoring plots built successfully.")
    print(f"Saved plots directory: {plots_dir}")
    print("\nGenerated files:")
    for p in sorted(plots_dir.glob("*.png")):
        print(p.name)


if __name__ == "__main__":
    main()