from pathlib import Path
import numpy as np
import pandas as pd


def normalize_site_id(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(".0", "", regex=False)
        .str.zfill(8)
    )


def safe_divide(num: pd.Series, den: pd.Series) -> pd.Series:
    num = pd.to_numeric(num, errors="coerce")
    den = pd.to_numeric(den, errors="coerce")
    return num / den.where(den.abs() > 1e-9, np.nan)


def build_rising_streak_proxy(site_df: pd.DataFrame) -> pd.Series:
    rising = (site_df["stage_change_1h"] > 0).fillna(False).astype(int).to_numpy()
    streak = np.zeros(len(site_df), dtype=float)

    current = 0
    for i, flag in enumerate(rising):
        if flag == 1:
            current += 1
        else:
            current = 0
        streak[i] = current

    return pd.Series(streak, index=site_df.index)


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    input_path = project_root / "data" / "processed" / "master_dataset_v2.csv"
    output_path = project_root / "data" / "processed" / "master_dataset_v4.csv"

    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    numeric_cols = [
        "stage_now",
        "discharge_now",
        "target_threshold_ft",
        "future_max_stage_24h",
        "label_exceed_24h",
        "stage_lag_1h",
        "stage_lag_3h",
        "stage_lag_6h",
        "stage_lag_12h",
        "stage_lag_24h",
        "discharge_lag_1h",
        "discharge_lag_6h",
        "discharge_lag_24h",
        "stage_roll_mean_3h",
        "stage_roll_mean_6h",
        "stage_roll_mean_24h",
        "stage_roll_max_6h",
        "stage_roll_max_24h",
        "stage_roll_std_24h",
        "discharge_roll_mean_24h",
        "stage_change_1h",
        "stage_change_3h",
        "stage_change_6h",
        "stage_change_24h",
        "discharge_change_3h",
        "discharge_change_24h",
        "rain_1d",
        "rain_3d",
        "rain_7d",
        "rain_14d",
        "rainy_days_count_7d",
        "stage_to_threshold_ratio",
        "threshold_gap",
        "near_threshold_flag",
        "has_full_lag_history",
        "has_weather_context",
        "has_discharge_now",
        "weather_quality_is_high",
        "weather_quality_is_medium",
        "stage_accel_1_3",
        "stage_accel_3_6",
        "stage_accel_6_24",
        "stage_relative_to_roll_max_24h",
        "discharge_relative_to_roll_mean_24h",
        "rain_3d_x_stage_ratio",
        "rain_7d_x_near_threshold",
        "stage_change_6h_x_threshold_gap",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(["site_id", "timestamp"]).reset_index(drop=True)

    # Deep causal features
    df["stage_now_minus_roll_mean_24h"] = df["stage_now"] - df["stage_roll_mean_24h"]
    df["stage_now_minus_roll_max_24h"] = df["stage_now"] - df["stage_roll_max_24h"]

    df["stage_change_ratio_1h_6h"] = safe_divide(df["stage_change_1h"], df["stage_change_6h"].abs())
    df["stage_change_ratio_3h_24h"] = safe_divide(df["stage_change_3h"], df["stage_change_24h"].abs())

    df["stage_volatility_pressure"] = safe_divide(df["stage_change_6h"], df["stage_roll_std_24h"])
    df["discharge_pressure_ratio"] = safe_divide(df["discharge_change_24h"], df["discharge_roll_mean_24h"].abs())

    df["rain_3d_x_stage_change_6h"] = df["rain_3d"] * df["stage_change_6h"]
    df["rain_7d_x_threshold_gap"] = df["rain_7d"] * df["threshold_gap"]
    df["rain_1d_x_stage_ratio"] = df["rain_1d"] * df["stage_to_threshold_ratio"]

    df["near_threshold_and_rising"] = (
        (df["near_threshold_flag"] == 1) & (df["stage_change_3h"] > 0)
    ).astype(int)

    df["recent_peak_pressure"] = safe_divide(df["stage_now"], df["stage_roll_max_6h"])
    df["recent_mean_pressure"] = safe_divide(df["stage_now"], df["stage_roll_mean_6h"])

    # Rising streak proxy per site
    streak_parts = []
    for _, site_df in df.groupby("site_id", group_keys=False):
        site_df = site_df.copy()
        site_df["rising_streak_proxy"] = build_rising_streak_proxy(site_df)
        streak_parts.append(site_df)

    df = pd.concat(streak_parts, ignore_index=True)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.sort_values(["site_id", "timestamp"]).reset_index(drop=True)
    df.to_csv(output_path, index=False)

    print("✅ Deep feature enrichment v4 completed successfully.")
    print(f"Saved to: {output_path}")
    print(f"Rows: {len(df)}")
    print(f"Unique sites: {df['site_id'].nunique()}")


if __name__ == "__main__":
    main()