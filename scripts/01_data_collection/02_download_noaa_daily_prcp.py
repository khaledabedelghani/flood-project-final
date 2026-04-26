from pathlib import Path
import os
import pandas as pd
import requests
import time


NOAA_DAILY_URL = "https://www.ncei.noaa.gov/access/services/data/v1"


def normalize_noaa_station_id(station_id: str) -> str:
    station_id = str(station_id).strip()
    if station_id.startswith("GHCND:"):
        station_id = station_id.replace("GHCND:", "", 1)
    return station_id


def fetch_noaa_daily_prcp(station_id: str, start_date: str, end_date: str) -> pd.DataFrame:
    clean_station_id = normalize_noaa_station_id(station_id)

    params = {
        "dataset": "daily-summaries",
        "stations": clean_station_id,
        "dataTypes": "PRCP",
        "startDate": start_date,
        "endDate": end_date,
        "format": "json",
        "includeAttributes": "false",
        "includeStationName": "true",
        "units": "standard",
    }

    headers = {}
    noaa_token = os.getenv("NOAA_TOKEN")
    if noaa_token:
        headers["token"] = noaa_token

    response = requests.get(NOAA_DAILY_URL, params=params, headers=headers, timeout=60)
    response.raise_for_status()

    payload = response.json()
    if not payload:
        return pd.DataFrame()

    return pd.DataFrame(payload)


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    metadata_path = project_root / "metadata" / "core_site_registry.csv"
    output_dir = project_root / "data" / "raw"
    output_path = output_dir / "noaa_daily_prcp_raw.csv"

    output_dir.mkdir(parents=True, exist_ok=True)

    registry = pd.read_csv(metadata_path, dtype=str)
    registry["site_id"] = (
        registry["site_id"]
        .astype(str)
        .str.strip()
        .str.replace(".0", "", regex=False)
        .str.zfill(8)
    )

    station_map = registry[
        ["site_id", "site_name", "weather_station_id", "weather_station_name"]
    ].drop_duplicates()

    start_date = "2021-01-01"
    end_date = "2025-12-31"

    all_frames = []

    for _, row in station_map.iterrows():
        site_id = str(row["site_id"]).strip()
        raw_station_id = str(row["weather_station_id"]).strip()
        clean_station_id = normalize_noaa_station_id(raw_station_id)
        site_name = row["site_name"]
        station_name = row["weather_station_name"]

        print(
            f"Downloading NOAA daily PRCP for site {site_id} "
            f"using station {raw_station_id} -> {clean_station_id}..."
        )

        try:
            station_df = fetch_noaa_daily_prcp(raw_station_id, start_date, end_date)

            if station_df.empty:
                print("  ! No NOAA rows returned")
                continue

            station_df["site_id"] = site_id
            station_df["site_name"] = site_name
            station_df["weather_station_id"] = raw_station_id
            station_df["weather_station_id_clean"] = clean_station_id
            station_df["weather_station_name"] = station_name

            all_frames.append(station_df)
            print(f"  ✓ rows: {len(station_df)}")
            time.sleep(0.5)

        except Exception as exc:
            print(f"  ✗ failed for station {raw_station_id}: {exc}")

    if not all_frames:
        raise ValueError(
            "No NOAA precipitation data was downloaded. "
            "Most likely the station format is wrong or the API returned no rows."
        )

    df = pd.concat(all_frames, ignore_index=True)
    df.to_csv(output_path, index=False)

    print("\n✅ NOAA daily precipitation raw data saved successfully.")
    print(f"Saved to: {output_path}")
    print(f"Total rows: {len(df)}")
    print(f"Unique sites: {df['site_id'].nunique()}")
    print("Sample cleaned station IDs:", df["weather_station_id_clean"].drop_duplicates().head().tolist())


if __name__ == "__main__":
    main()