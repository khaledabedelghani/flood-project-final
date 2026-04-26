from pathlib import Path
import pandas as pd


def normalize_site_id(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(".0", "", regex=False)
        .str.zfill(8)
    )


def build_future_max_stage(site_df: pd.DataFrame, horizon_hours: int = 24) -> pd.DataFrame:
    site_df = site_df.sort_values("timestamp").reset_index(drop=True).copy()

    timestamps = site_df["timestamp"]
    stage_values = site_df["stage_now"].to_numpy()

    future_max_values = []

    for current_time in timestamps:
        window_end = current_time + pd.Timedelta(hours=horizon_hours)

        mask = (timestamps > current_time) & (timestamps <= window_end)
        future_values = site_df.loc[mask, "stage_now"]

        if future_values.dropna().empty:
            future_max_values.append(pd.NA)
        else:
            future_max_values.append(future_values.max())

    site_df["future_max_stage_24h"] = future_max_values
    return site_df


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    input_path = project_root / "data" / "interim" / "aligned_hourly_weather_base.csv"
    output_dir = project_root / "data" / "interim"
    output_path = output_dir / "aligned_with_target.csv"

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["stage_now"] = pd.to_numeric(df["stage_now"], errors="coerce")
    df["target_threshold_ft"] = pd.to_numeric(df["target_threshold_ft"], errors="coerce")

    df = df.dropna(subset=["site_id", "timestamp", "target_threshold_ft"]).copy()
    df = df.sort_values(["site_id", "timestamp"]).reset_index(drop=True)

    processed_sites = []

    for site_id, site_df in df.groupby("site_id", group_keys=False):
        print(f"Building target for site {site_id}...")
        site_result = build_future_max_stage(site_df, horizon_hours=24)
        processed_sites.append(site_result)

    result = pd.concat(processed_sites, ignore_index=True)

    result["label_exceed_24h"] = (
        result["future_max_stage_24h"] > result["target_threshold_ft"]
    ).astype("Int64")

    result.to_csv(output_path, index=False)

    print("\n✅ Exceedance target built successfully.")
    print(f"Saved to: {output_path}")
    print(f"Rows: {len(result)}")
    print(f"Unique sites: {result['site_id'].nunique()}")
    print("Missing future_max_stage_24h:", int(result["future_max_stage_24h"].isna().sum()))
    print("Positive labels:", int((result["label_exceed_24h"] == 1).sum()))
    print("Negative labels:", int((result["label_exceed_24h"] == 0).sum()))


if __name__ == "__main__":
    main()