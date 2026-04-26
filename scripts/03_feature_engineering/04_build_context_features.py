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
    input_path = project_root / "data" / "interim" / "hydrologic_weather_features.csv"
    output_dir = project_root / "data" / "processed"
    output_path = output_dir / "master_dataset_v1.csv"

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    numeric_cols = [
        "stage_now",
        "discharge_now",
        "target_threshold_ft",
        "future_max_stage_24h",
        "label_exceed_24h",
        "rain_1d",
        "rain_3d",
        "rain_7d",
        "rain_14d",
        "rainy_days_count_7d",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Context features tied to threshold
    df["stage_to_threshold_ratio"] = df["stage_now"] / df["target_threshold_ft"]
    df["threshold_gap"] = df["target_threshold_ft"] - df["stage_now"]

    # Near-threshold flag: can be tuned later
    df["near_threshold_flag"] = (
        (df["stage_to_threshold_ratio"] >= 0.90).fillna(False).astype(int)
    )

    # Seasonal features
    df["month"] = df["timestamp"].dt.month
    df["day_of_year"] = df["timestamp"].dt.dayofyear

    # Optional simple discharge availability flag
    df["has_discharge_now"] = df["discharge_now"].notna().astype(int)

    df = df.sort_values(["site_id", "timestamp"]).reset_index(drop=True)

    df.to_csv(output_path, index=False)

    print("✅ Context features built successfully.")
    print(f"Saved to: {output_path}")
    print(f"Rows: {len(df)}")
    print(f"Unique sites: {df['site_id'].nunique()}")
    print("Near-threshold rows:", int(df["near_threshold_flag"].sum()))
    print("Rows with discharge available:", int(df["has_discharge_now"].sum()))
    print("Rows without discharge available:", int((df["has_discharge_now"] == 0).sum()))


if __name__ == "__main__":
    main()