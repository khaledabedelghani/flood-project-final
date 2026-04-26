from pathlib import Path
import pandas as pd


def normalize_site_id(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(".0", "", regex=False)
        .str.zfill(8)
    )


def add_time_lag_feature(
    base_df: pd.DataFrame,
    source_df: pd.DataFrame,
    value_col: str,
    lag_hours: int,
    output_col: str,
) -> pd.DataFrame:
    lagged = source_df[["site_id", "timestamp", value_col]].copy()
    lagged["timestamp"] = lagged["timestamp"] + pd.Timedelta(hours=lag_hours)
    lagged = lagged.rename(columns={value_col: output_col})

    merged = pd.merge_asof(
        base_df.sort_values(["site_id", "timestamp"]),
        lagged.sort_values(["site_id", "timestamp"]),
        on="timestamp",
        by="site_id",
        direction="backward",
        tolerance=pd.Timedelta(minutes=30),
    )

    return merged


def build_site_features(site_df: pd.DataFrame) -> pd.DataFrame:
    site_df = site_df.sort_values("timestamp").reset_index(drop=True).copy()

    # Stage lags
    for lag_h in [1, 3, 6, 12, 24]:
        site_df = add_time_lag_feature(
            site_df,
            site_df,
            value_col="stage_now",
            lag_hours=lag_h,
            output_col=f"stage_lag_{lag_h}h",
        )

    # Discharge lags
    for lag_h in [1, 6, 24]:
        site_df = add_time_lag_feature(
            site_df,
            site_df,
            value_col="discharge_now",
            lag_hours=lag_h,
            output_col=f"discharge_lag_{lag_h}h",
        )

    # Rolling features
    stage_series = site_df.set_index("timestamp")["stage_now"].sort_index()
    discharge_series = site_df.set_index("timestamp")["discharge_now"].sort_index()

    site_df = site_df.set_index("timestamp").sort_index()

    site_df["stage_roll_mean_3h"] = stage_series.rolling("3h", min_periods=1).mean()
    site_df["stage_roll_mean_6h"] = stage_series.rolling("6h", min_periods=1).mean()
    site_df["stage_roll_mean_24h"] = stage_series.rolling("24h", min_periods=1).mean()

    site_df["stage_roll_max_6h"] = stage_series.rolling("6h", min_periods=1).max()
    site_df["stage_roll_max_24h"] = stage_series.rolling("24h", min_periods=1).max()
    site_df["stage_roll_std_24h"] = stage_series.rolling("24h", min_periods=2).std()

    site_df["discharge_roll_mean_24h"] = discharge_series.rolling("24h", min_periods=1).mean()

    site_df = site_df.reset_index()

    # Change features
    site_df["stage_change_1h"] = site_df["stage_now"] - site_df["stage_lag_1h"]
    site_df["stage_change_3h"] = site_df["stage_now"] - site_df["stage_lag_3h"]
    site_df["stage_change_6h"] = site_df["stage_now"] - site_df["stage_lag_6h"]
    site_df["stage_change_24h"] = site_df["stage_now"] - site_df["stage_lag_24h"]

    site_df["discharge_change_3h"] = site_df["discharge_now"] - site_df["discharge_lag_1h"]
    site_df["discharge_change_24h"] = site_df["discharge_now"] - site_df["discharge_lag_24h"]

    return site_df


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    input_path = project_root / "data" / "interim" / "aligned_with_target.csv"
    output_dir = project_root / "data" / "interim"
    output_path = output_dir / "hydrologic_features.csv"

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
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["site_id", "timestamp"]).copy()
    df = df.sort_values(["site_id", "timestamp"]).reset_index(drop=True)

    all_sites = []

    for site_id, site_df in df.groupby("site_id", group_keys=False):
        print(f"Building hydrologic features for site {site_id}...")
        site_result = build_site_features(site_df)
        all_sites.append(site_result)

    result = pd.concat(all_sites, ignore_index=True)

    required_lag_cols = [
        "stage_lag_1h",
        "stage_lag_3h",
        "stage_lag_6h",
        "stage_lag_12h",
        "stage_lag_24h",
    ]
    result["has_full_lag_history"] = result[required_lag_cols].notna().all(axis=1).astype(int)

    result.to_csv(output_path, index=False)

    print("\n✅ Hydrologic features built successfully.")
    print(f"Saved to: {output_path}")
    print(f"Rows: {len(result)}")
    print(f"Unique sites: {result['site_id'].nunique()}")
    print("Rows with full lag history:", int(result["has_full_lag_history"].sum()))
    print("Rows without full lag history:", int((result["has_full_lag_history"] == 0).sum()))


if __name__ == "__main__":
    main()