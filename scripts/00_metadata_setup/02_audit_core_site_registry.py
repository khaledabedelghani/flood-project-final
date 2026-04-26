from pathlib import Path
import pandas as pd


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    metadata_dir = project_root / "metadata"
    results_dir = project_root / "data" / "results"

    registry_path = metadata_dir / "core_site_registry.csv"
    audit_output_path = results_dir / "core_site_registry_audit_v1.csv"

    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(registry_path)
    df["site_id"] = df["site_id"].astype(str).str.strip()

    audit_rows = []

    audit_rows.append(
        {"check_name": "row_count", "value": len(df), "status": "info"}
    )
    audit_rows.append(
        {"check_name": "unique_site_ids", "value": df["site_id"].nunique(), "status": "info"}
    )
    audit_rows.append(
        {
            "check_name": "duplicate_site_ids",
            "value": int(df["site_id"].duplicated().sum()),
            "status": "pass" if df["site_id"].duplicated().sum() == 0 else "fail",
        }
    )
    audit_rows.append(
        {
            "check_name": "missing_target_threshold_ft",
            "value": int(df["target_threshold_ft"].isna().sum()),
            "status": "pass" if df["target_threshold_ft"].isna().sum() == 0 else "fail",
        }
    )
    audit_rows.append(
        {
            "check_name": "missing_weather_station_id",
            "value": int(df["weather_station_id"].isna().sum()),
            "status": "pass" if df["weather_station_id"].isna().sum() == 0 else "fail",
        }
    )
    audit_rows.append(
        {
            "check_name": "missing_weather_quality_label",
            "value": int(df["weather_quality_label"].isna().sum()),
            "status": "pass" if df["weather_quality_label"].isna().sum() == 0 else "fail",
        }
    )

    quality_counts = df["weather_quality_label"].value_counts(dropna=False).to_dict()
    for label, count in quality_counts.items():
        audit_rows.append(
            {
                "check_name": f"weather_quality_count_{label}",
                "value": int(count),
                "status": "info",
            }
        )

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(audit_output_path, index=False)

    print("✅ Registry audit completed.")
    print(f"Saved audit report to: {audit_output_path}")
    print("\nQuick summary:")
    print(audit_df.to_string(index=False))


if __name__ == "__main__":
    main()