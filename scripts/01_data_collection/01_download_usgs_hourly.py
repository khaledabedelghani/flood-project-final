from pathlib import Path
import pandas as pd
import requests
import time


USGS_IV_URL = "https://waterservices.usgs.gov/nwis/iv/"


def normalize_site_id(value: str) -> str:
    return str(value).strip().replace(".0", "").zfill(8)


def fetch_usgs_iv(site_id: str, parameter_cd: str, start_dt: str, end_dt: str) -> list[dict]:
    params = {
        "format": "json",
        "sites": site_id,
        "parameterCd": parameter_cd,
        "startDT": start_dt,
        "endDT": end_dt,
        "siteStatus": "all",
    }

    response = requests.get(USGS_IV_URL, params=params, timeout=60)
    response.raise_for_status()
    payload = response.json()

    results = []
    time_series = payload.get("value", {}).get("timeSeries", [])

    for series in time_series:
        variable_name = series.get("variable", {}).get("variableName", "").strip()
        values_block = series.get("values", [])
        if not values_block:
            continue

        for entry in values_block[0].get("value", []):
            results.append(
                {
                    "site_id": site_id,
                    "parameter_cd": parameter_cd,
                    "variable_name": variable_name,
                    "timestamp": entry.get("dateTime"),
                    "value": entry.get("value"),
                    "qualifiers": ",".join(entry.get("qualifiers", [])),
                }
            )

    return results


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    metadata_path = project_root / "metadata" / "core_site_registry.csv"
    output_dir = project_root / "data" / "raw"
    output_path = output_dir / "usgs_hourly_raw.csv"

    output_dir.mkdir(parents=True, exist_ok=True)

    registry = pd.read_csv(metadata_path, dtype=str)
    registry["site_id"] = registry["site_id"].apply(normalize_site_id)
    site_ids = registry["site_id"].drop_duplicates().tolist()

    parameter_map = {
        "00065": "stage_ft",
        "00060": "discharge_cfs",
    }

    start_dt = "2021-01-01T00:00:00"
    end_dt = "2025-12-31T23:59:59"

    all_rows = []

    for site_id in site_ids:
        print(f"Downloading USGS hourly data for site {site_id}...")

        for parameter_cd in parameter_map:
            try:
                rows = fetch_usgs_iv(site_id, parameter_cd, start_dt, end_dt)
                for row in rows:
                    row["parameter_label"] = parameter_map[parameter_cd]
                all_rows.extend(rows)
                print(f"  ✓ parameter {parameter_cd}: {len(rows)} rows")
                time.sleep(0.5)
            except Exception as exc:
                print(f"  ✗ parameter {parameter_cd} failed for site {site_id}: {exc}")

    if not all_rows:
        raise ValueError(
            "No USGS hourly data was downloaded. "
            "Most likely the site IDs were malformed or the API returned no rows."
        )

    df = pd.DataFrame(all_rows)
    df["site_id"] = df["site_id"].apply(normalize_site_id)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    df.to_csv(output_path, index=False)

    print("\n✅ USGS hourly raw data saved successfully.")
    print(f"Saved to: {output_path}")
    print(f"Total rows: {len(df)}")
    print(f"Unique sites: {df['site_id'].nunique()}")
    print("Sample site IDs in output:", df["site_id"].drop_duplicates().head().tolist())


if __name__ == "__main__":
    main()