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
    input_path = project_root / "data" / "raw" / "noaa_daily_prcp_raw.csv"
    output_dir = project_root / "data" / "interim"
    output_path = output_dir / "noaa_daily_prcp_clean.csv"

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, dtype={"site_id": str})

    df.columns = [c.strip() for c in df.columns]
    df["site_id"] = normalize_site_id(df["site_id"])

    # NOAA daily summaries usually contain DATE and PRCP
    if "DATE" not in df.columns:
        raise ValueError("Expected column 'DATE' not found in NOAA raw file.")
    if "PRCP" not in df.columns:
        raise ValueError("Expected column 'PRCP' not found in NOAA raw file.")

    df["date"] = pd.to_datetime(df["DATE"], errors="coerce").dt.date
    df["prcp"] = pd.to_numeric(df["PRCP"], errors="coerce")

    # Keep useful columns if they exist
    keep_cols = [
        c for c in [
            "site_id",
            "site_name",
            "weather_station_id",
            "weather_station_id_clean",
            "weather_station_name",
            "date",
            "prcp",
        ]
        if c in df.columns
    ]

    df = df[keep_cols].copy()

    # Drop rows with critical missing values
    df = df.dropna(subset=["site_id", "date", "prcp"])

    # Remove duplicates at same site/date by keeping last row
    df = df.sort_values(["site_id", "date"]).drop_duplicates(
        subset=["site_id", "date"],
        keep="last"
    )

    df = df.sort_values(["site_id", "date"]).reset_index(drop=True)

    df.to_csv(output_path, index=False)

    print("✅ NOAA daily precipitation clean data saved successfully.")
    print(f"Saved to: {output_path}")
    print(f"Rows: {len(df)}")
    print(f"Unique sites: {df['site_id'].nunique()}")
    print("Missing prcp:", int(df["prcp"].isna().sum()))


if __name__ == "__main__":
    main()