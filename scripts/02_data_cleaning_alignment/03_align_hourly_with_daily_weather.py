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

    usgs_path = project_root / "data" / "interim" / "usgs_hourly_clean.csv"
    noaa_path = project_root / "data" / "interim" / "noaa_daily_prcp_clean.csv"
    registry_path = project_root / "metadata" / "core_site_registry.csv"

    output_dir = project_root / "data" / "interim"
    output_path = output_dir / "aligned_hourly_weather_base.csv"

    output_dir.mkdir(parents=True, exist_ok=True)

    usgs = pd.read_csv(usgs_path, dtype={"site_id": str})
    noaa = pd.read_csv(noaa_path, dtype={"site_id": str})
    registry = pd.read_csv(registry_path, dtype={"site_id": str})

    usgs["site_id"] = normalize_site_id(usgs["site_id"])
    noaa["site_id"] = normalize_site_id(noaa["site_id"])
    registry["site_id"] = normalize_site_id(registry["site_id"])

    usgs["timestamp"] = pd.to_datetime(usgs["timestamp"], errors="coerce", utc=True)
    noaa["date"] = pd.to_datetime(noaa["date"], errors="coerce").dt.date
    noaa["prcp"] = pd.to_numeric(noaa["prcp"], errors="coerce")
    registry["target_threshold_ft"] = pd.to_numeric(registry["target_threshold_ft"], errors="coerce")

    usgs = usgs.dropna(subset=["site_id", "timestamp"])
    noaa = noaa.dropna(subset=["site_id", "date", "prcp"])

    print("USGS rows before metadata merge:", len(usgs))
    print("NOAA rows before daily feature build:", len(noaa))
    print("Registry rows:", len(registry))

    registry_keep = registry[
        [
            "site_id",
            "site_name",
            "river_name",
            "state",
            "region",
            "target_threshold_ft",
            "weather_station_id",
            "weather_station_name",
            "weather_quality_label",
        ]
    ].drop_duplicates()

    aligned = usgs.merge(
        registry_keep,
        on="site_id",
        how="left",
        validate="many_to_one",
    )

    print("Rows after metadata merge:", len(aligned))

    aligned["timestamp_date"] = aligned["timestamp"].dt.date
    aligned["weather_ref_date"] = aligned["timestamp_date"] - pd.Timedelta(days=1)

    noaa_daily = noaa[["site_id", "date", "prcp"]].copy()
    noaa_daily = noaa_daily.sort_values(["site_id", "date"]).reset_index(drop=True)

    noaa_daily["rain_1d"] = noaa_daily["prcp"]
    noaa_daily["rain_3d"] = (
        noaa_daily.groupby("site_id")["prcp"]
        .rolling(window=3, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )
    noaa_daily["rain_7d"] = (
        noaa_daily.groupby("site_id")["prcp"]
        .rolling(window=7, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )
    noaa_daily["rain_14d"] = (
        noaa_daily.groupby("site_id")["prcp"]
        .rolling(window=14, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )
    noaa_daily["rainy_days_count_7d"] = (
        (noaa_daily["prcp"] > 0).astype(int)
        .groupby(noaa_daily["site_id"])
        .rolling(window=7, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )

    aligned = aligned.merge(
        noaa_daily[
            [
                "site_id",
                "date",
                "rain_1d",
                "rain_3d",
                "rain_7d",
                "rain_14d",
                "rainy_days_count_7d",
            ]
        ],
        left_on=["site_id", "weather_ref_date"],
        right_on=["site_id", "date"],
        how="left",
    )

    print("Rows after weather merge:", len(aligned))

    aligned["has_weather_context"] = aligned["rain_1d"].notna().astype(int)

    final_columns = [
        "site_id",
        "site_name",
        "river_name",
        "state",
        "region",
        "timestamp",
        "stage_now",
        "discharge_now",
        "target_threshold_ft",
        "weather_station_id",
        "weather_station_name",
        "weather_quality_label",
        "weather_ref_date",
        "rain_1d",
        "rain_3d",
        "rain_7d",
        "rain_14d",
        "rainy_days_count_7d",
        "has_weather_context",
    ]

    aligned = aligned[final_columns].sort_values(["site_id", "timestamp"]).reset_index(drop=True)

    aligned.to_csv(output_path, index=False)

    print("✅ Hourly hydrology aligned with daily weather successfully.")
    print(f"Saved to: {output_path}")
    print(f"Rows: {len(aligned)}")
    print(f"Unique sites: {aligned['site_id'].nunique()}")
    print("Rows with weather context:", int(aligned["has_weather_context"].sum()))
    print("Rows without weather context:", int((aligned["has_weather_context"] == 0).sum()))


if __name__ == "__main__":
    main()