from pathlib import Path
import pandas as pd
import numpy as np


def normalize_site_id(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(".0", "", regex=False)
        .str.zfill(8)
    )


def main():
    project_root = Path(__file__).resolve().parents[2]

    input_path = project_root / "data" / "results" / "deployment_outputs" / "final_ensemble_predictions.csv"
    output_dir = project_root / "data" / "results" / "monitoring"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "monitoring_summary.csv"
    risk_path = output_dir / "monitoring_risk_bucket_summary.csv"
    site_path = output_dir / "monitoring_site_alert_summary.csv"
    drift_path = output_dir / "monitoring_score_distribution_summary.csv"
    missing_path = output_dir / "monitoring_missingness_summary.csv"

    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    numeric_cols = ["cat_score", "xgb_score", "ensemble_score", "prediction", "decision_threshold"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # -----------------------------
    # 1) Overall monitoring summary
    # -----------------------------
    total_rows = len(df)
    predicted_positive_rate = float((df["prediction"] == 1).mean()) if total_rows > 0 else np.nan
    critical_rate = float((df["risk_bucket"] == "critical").mean()) if total_rows > 0 else np.nan
    high_or_critical_rate = float(df["risk_bucket"].isin(["high", "critical"]).mean()) if total_rows > 0 else np.nan

    summary_df = pd.DataFrame([{
        "total_rows": total_rows,
        "predicted_positive_rows": int((df["prediction"] == 1).sum()),
        "predicted_negative_rows": int((df["prediction"] == 0).sum()),
        "predicted_positive_rate": predicted_positive_rate,
        "critical_rate": critical_rate,
        "high_or_critical_rate": high_or_critical_rate,
        "avg_cat_score": float(df["cat_score"].mean()),
        "avg_xgb_score": float(df["xgb_score"].mean()),
        "avg_ensemble_score": float(df["ensemble_score"].mean()),
        "decision_threshold": float(df["decision_threshold"].dropna().iloc[0]) if df["decision_threshold"].notna().any() else np.nan,
    }])

    # -----------------------------
    # 2) Risk bucket summary
    # -----------------------------
    risk_order = ["low", "moderate", "high", "critical"]
    if "risk_bucket" in df.columns:
        df["risk_bucket"] = pd.Categorical(df["risk_bucket"], categories=risk_order, ordered=True)

    risk_df = (
        df.groupby("risk_bucket", dropna=False)
        .agg(
            rows=("risk_bucket", "size"),
            predicted_positives=("prediction", "sum"),
            avg_score=("ensemble_score", "mean"),
        )
        .reset_index()
    )

    # -----------------------------
    # 3) Site-level alert summary
    # -----------------------------
    group_cols = [c for c in ["site_id", "site_name", "state", "region"] if c in df.columns]

    site_df = (
        df.groupby(group_cols, dropna=False)
        .agg(
            rows=("site_id", "size"),
            predicted_positives=("prediction", "sum"),
            avg_ensemble_score=("ensemble_score", "mean"),
            max_ensemble_score=("ensemble_score", "max"),
            critical_rows=("risk_bucket", lambda x: int((x == "critical").sum())),
            high_rows=("risk_bucket", lambda x: int((x == "high").sum())),
        )
        .reset_index()
    )

    site_df["predicted_positive_rate"] = site_df["predicted_positives"] / site_df["rows"]
    site_df["critical_rate"] = site_df["critical_rows"] / site_df["rows"]
    site_df["high_or_critical_rows"] = site_df["high_rows"] + site_df["critical_rows"]
    site_df["high_or_critical_rate"] = site_df["high_or_critical_rows"] / site_df["rows"]

    site_df = site_df.sort_values(
        ["predicted_positives", "critical_rows", "avg_ensemble_score"],
        ascending=False
    )

    # -----------------------------
    # 4) Score distribution summary
    # -----------------------------
    drift_df = pd.DataFrame([{
        "score_min": float(df["ensemble_score"].min()),
        "score_p01": float(df["ensemble_score"].quantile(0.01)),
        "score_p05": float(df["ensemble_score"].quantile(0.05)),
        "score_p25": float(df["ensemble_score"].quantile(0.25)),
        "score_p50": float(df["ensemble_score"].quantile(0.50)),
        "score_p75": float(df["ensemble_score"].quantile(0.75)),
        "score_p90": float(df["ensemble_score"].quantile(0.90)),
        "score_p95": float(df["ensemble_score"].quantile(0.95)),
        "score_p99": float(df["ensemble_score"].quantile(0.99)),
        "score_max": float(df["ensemble_score"].max()),
    }])

    # -----------------------------
    # 5) Missingness summary
    # -----------------------------
    missing_rows = []
    for col in df.columns:
        missing_rows.append({
            "column_name": col,
            "missing_count": int(df[col].isna().sum()),
            "missing_rate": float(df[col].isna().mean()),
        })

    missing_df = pd.DataFrame(missing_rows).sort_values(
        ["missing_rate", "missing_count"],
        ascending=False
    )

    # save outputs
    summary_df.to_csv(summary_path, index=False)
    risk_df.to_csv(risk_path, index=False)
    site_df.to_csv(site_path, index=False)
    drift_df.to_csv(drift_path, index=False)
    missing_df.to_csv(missing_path, index=False)

    print("✅ Monitoring summaries built successfully.")
    print(f"Saved monitoring summary to: {summary_path}")
    print(f"Saved risk bucket summary to: {risk_path}")
    print(f"Saved site alert summary to: {site_path}")
    print(f"Saved score distribution summary to: {drift_path}")
    print(f"Saved missingness summary to: {missing_path}")

    print("\nOverall monitoring summary:")
    print(summary_df.to_string(index=False))

    print("\nRisk bucket summary:")
    print(risk_df.to_string(index=False))

    print("\nTop sites by predicted positives:")
    print(site_df.head(10).to_string(index=False))

    print("\nTop missingness columns:")
    print(missing_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()