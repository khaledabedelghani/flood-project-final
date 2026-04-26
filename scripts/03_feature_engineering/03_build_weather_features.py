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
    input_path = project_root / "data" / "interim" / "hydrologic_features.csv"
    output_dir = project_root / "data" / "interim"
    output_path = output_dir / "hydrologic_weather_features.csv"

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])

    weather_cols = [
        "rain_1d",
        "rain_3d",
        "rain_7d",
        "rain_14d",
        "rainy_days_count_7d",
        "has_weather_context",
        "weather_quality_label",
        "weather_ref_date",
        "weather_station_id",
        "weather_station_name",
    ]

    for col in ["rain_1d", "rain_3d", "rain_7d", "rain_14d", "rainy_days_count_7d"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "has_weather_context" in df.columns:
        df["has_weather_context"] = pd.to_numeric(df["has_weather_context"], errors="coerce").fillna(0).astype(int)

    missing_cols = [col for col in weather_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected weather columns: {missing_cols}")

    df = df.sort_values(["site_id", "timestamp"]).reset_index(drop=True)

    df.to_csv(output_path, index=False)

    print("✅ Weather features staged successfully.")
    print(f"Saved to: {output_path}")
    print(f"Rows: {len(df)}")
    print(f"Unique sites: {df['site_id'].nunique()}")
    print("Rows with weather context:", int(df["has_weather_context"].sum()))
    print("Rows without weather context:", int((df["has_weather_context"] == 0).sum()))


if __name__ == "__main__":
    main()