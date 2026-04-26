from pathlib import Path
import pandas as pd


def normalize_site_id(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(".0", "", regex=False)
        .str.zfill(8)
    )


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    input_path = project_root / "data" / "interim" / "aligned_hourly_weather_base.csv"
    output_dir = project_root / "data" / "results"
    output_path = output_dir / "aligned_dataset_audit_v1.csv"

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    summary_rows = []

    summary_rows.append({"metric": "total_rows", "value": int(len(df))})
    summary_rows.append({"metric": "unique_sites", "value": int(df["site_id"].nunique())})
    summary_rows.append({"metric": "missing_stage_now", "value": int(df["stage_now"].isna().sum())})
    summary_rows.append({"metric": "missing_discharge_now", "value": int(df["discharge_now"].isna().sum())})
    summary_rows.append({"metric": "rows_with_weather_context", "value": int(df["has_weather_context"].sum())})
    summary_rows.append(
        {
            "metric": "rows_without_weather_context",
            "value": int((df["has_weather_context"] == 0).sum()),
        }
    )

    summary_df = pd.DataFrame(summary_rows)

    per_site = (
        df.groupby("site_id")
        .agg(
            site_name=("site_name", "first"),
            rows=("site_id", "size"),
            min_timestamp=("timestamp", "min"),
            max_timestamp=("timestamp", "max"),
            missing_stage_now=("stage_now", lambda s: int(s.isna().sum())),
            missing_discharge_now=("discharge_now", lambda s: int(s.isna().sum())),
            rows_with_weather_context=("has_weather_context", lambda s: int(s.sum())),
        )
        .reset_index()
    )

    per_site["rows_without_weather_context"] = (
        per_site["rows"] - per_site["rows_with_weather_context"]
    )

    # Save as one CSV with section marker
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("section,metric,value\n")
        for _, row in summary_df.iterrows():
            f.write(f"overall,{row['metric']},{row['value']}\n")

        f.write("\nsection,site_id,site_name,rows,min_timestamp,max_timestamp,missing_stage_now,missing_discharge_now,rows_with_weather_context,rows_without_weather_context\n")
        per_site.to_csv(f, index=False, header=False)

    print("✅ Aligned dataset audit completed.")
    print(f"Saved to: {output_path}")
    print("\nOverall summary:")
    print(summary_df.to_string(index=False))
    print("\nPer-site preview:")
    print(per_site.head().to_string(index=False))


if __name__ == "__main__":
    main()