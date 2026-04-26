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
    input_path = project_root / "data" / "processed" / "master_dataset_v1.csv"
    output_path = project_root / "data" / "processed" / "master_dataset_v1_filtered.csv"

    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    numeric_cols = [
        "stage_now",
        "target_threshold_ft",
        "future_max_stage_24h",
        "label_exceed_24h",
        "has_full_lag_history",
        "has_weather_context",
        "has_discharge_now",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    before_rows = len(df)

    filtered = df.copy()

    # critical fields
    filtered = filtered.dropna(subset=[
        "site_id",
        "timestamp",
        "stage_now",
        "target_threshold_ft",
        "label_exceed_24h",
    ])

    # keep only rows with full lag history
    filtered = filtered[filtered["has_full_lag_history"] == 1].copy()

    # keep only rows with weather context
    filtered = filtered[filtered["has_weather_context"] == 1].copy()

    # label should be binary
    filtered = filtered[filtered["label_exceed_24h"].isin([0, 1])].copy()

    filtered = filtered.sort_values(["site_id", "timestamp"]).reset_index(drop=True)

    filtered.to_csv(output_path, index=False)

    print("✅ Valid rows filtered successfully.")
    print(f"Saved to: {output_path}")
    print(f"Rows before filtering: {before_rows}")
    print(f"Rows after filtering: {len(filtered)}")
    print(f"Removed rows: {before_rows - len(filtered)}")
    print(f"Unique sites kept: {filtered['site_id'].nunique()}")
    print("Positive labels:", int((filtered["label_exceed_24h"] == 1).sum()))
    print("Negative labels:", int((filtered["label_exceed_24h"] == 0).sum()))


if __name__ == "__main__":
    main()