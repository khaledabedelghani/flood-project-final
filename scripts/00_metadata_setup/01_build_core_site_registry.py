from pathlib import Path
import pandas as pd


def normalize_site_id(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.replace(".0", "", regex=False).str.zfill(8)


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    metadata_dir = project_root / "metadata"

    core_sites_path = metadata_dir / "core_sites.csv"
    core_weather_path = metadata_dir / "core_weather_mapping.csv"
    output_path = metadata_dir / "core_site_registry.csv"

    core_sites = pd.read_csv(core_sites_path, dtype=str)
    core_weather = pd.read_csv(core_weather_path, dtype=str)

    core_sites.columns = [c.strip() for c in core_sites.columns]
    core_weather.columns = [c.strip() for c in core_weather.columns]

    core_sites["site_id"] = normalize_site_id(core_sites["site_id"])
    core_weather["site_id"] = normalize_site_id(core_weather["site_id"])

    if core_sites["site_id"].duplicated().any():
        dupes = core_sites.loc[core_sites["site_id"].duplicated(), "site_id"].tolist()
        raise ValueError(f"Duplicate site_id values found in core_sites.csv: {dupes}")

    if core_weather["site_id"].duplicated().any():
        dupes = core_weather.loc[core_weather["site_id"].duplicated(), "site_id"].tolist()
        raise ValueError(f"Duplicate site_id values found in core_weather_mapping.csv: {dupes}")

    registry = core_sites.merge(
        core_weather[
            [
                "site_id",
                "weather_station_id",
                "weather_station_name",
                "distance_km",
                "datacoverage",
                "success_years",
                "empty_years",
                "failed_years",
                "total_days_found",
                "weather_quality_label",
            ]
        ],
        on="site_id",
        how="inner",
        validate="one_to_one",
    )

    desired_columns = [
        "site_id",
        "site_name",
        "river_name",
        "state",
        "nwps_id",
        "target_threshold_ft",
        "action_stage_ft",
        "region",
        "notes",
        "weather_station_id",
        "weather_station_name",
        "distance_km",
        "datacoverage",
        "success_years",
        "empty_years",
        "failed_years",
        "total_days_found",
        "weather_quality_label",
    ]

    registry = registry[desired_columns]

    required_columns = [
        "site_id",
        "site_name",
        "target_threshold_ft",
        "weather_station_id",
        "weather_quality_label",
    ]

    missing_summary = {col: int(registry[col].isna().sum()) for col in required_columns}
    if any(count > 0 for count in missing_summary.values()):
        raise ValueError(f"Missing required values found after merge: {missing_summary}")

    registry.to_csv(output_path, index=False)

    print("✅ core_site_registry.csv created successfully.")
    print(f"Saved to: {output_path}")
    print(f"Number of sites: {len(registry)}")
    print("Sample site IDs:", registry["site_id"].head().tolist())


if __name__ == "__main__":
    main()