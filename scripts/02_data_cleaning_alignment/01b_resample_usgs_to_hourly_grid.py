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
    input_path = project_root / "data" / "interim" / "usgs_hourly_clean.csv"
    output_dir = project_root / "data" / "interim"
    output_path = output_dir / "usgs_hourly_regular.csv"

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["stage_now"] = pd.to_numeric(df["stage_now"], errors="coerce")
    df["discharge_now"] = pd.to_numeric(df["discharge_now"], errors="coerce")

    df = df.dropna(subset=["site_id", "timestamp"]).copy()

    # Floor to the hour bucket
    df["hour_bucket"] = df["timestamp"].dt.floor("h")

    # Sort so that "last observation in the hour" is really the most recent one
    df = df.sort_values(["site_id", "hour_bucket", "timestamp"]).reset_index(drop=True)

    # Keep last observation per site per hour
    regular = df.groupby(["site_id", "hour_bucket"], as_index=False).last()

    # Rename hour_bucket -> timestamp for the regularized output
    regular = regular.rename(columns={"hour_bucket": "timestamp_hourly"})

    # Keep clean output columns
    keep_cols = [
        "site_id",
        "timestamp_hourly",
        "stage_now",
        "discharge_now",
    ]
    regular = regular[keep_cols].copy()
    regular = regular.rename(columns={"timestamp_hourly": "timestamp"})

    regular = regular.sort_values(["site_id", "timestamp"]).reset_index(drop=True)
    regular.to_csv(output_path, index=False)

    print("✅ USGS data resampled to regular hourly grid successfully.")
    print(f"Saved to: {output_path}")
    print(f"Rows before resampling: {len(df)}")
    print(f"Rows after resampling: {len(regular)}")
    print(f"Unique sites: {regular['site_id'].nunique()}")
    print("Missing stage_now:", int(regular["stage_now"].isna().sum()))
    print("Missing discharge_now:", int(regular["discharge_now"].isna().sum()))


if __name__ == "__main__":
    main()