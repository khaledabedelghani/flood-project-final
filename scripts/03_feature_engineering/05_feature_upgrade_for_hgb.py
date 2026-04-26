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
    den = pd.to_numeric(den, errors="coerce")
    num = pd.to_numeric(num, errors="coerce")
    result = num / den.where(den.abs() > 1e-9, np.nan)
    return result


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    input_path = project_root / "data" / "processed" / "master_dataset_v1.csv"
    output_path = project_root / "data" / "processed" / "master_dataset_v2.csv"

    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    numeric_cols = [
        "stage_now",
        "discharge_now",
        "target_threshold_ft",
        "stage_change_1h",
        "stage_change_3h",
        "stage_change_6h",
        "stage_change_24h",
        "discharge_roll_mean_24h",
        "stage_roll_max_24h",
        "rain_3d",
        "rain_7d",
        "stage_to_threshold_ratio",
        "threshold_gap",
        "near_threshold_flag",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Weather quality encoding
    df["weather_quality_is_high"] = (df["weather_quality_label"] == "high").astype(int)
    df["weather_quality_is_medium"] = (df["weather_quality_label"] == "medium").astype(int)

    # Stage acceleration
    df["stage_accel_1_3"] = df["stage_change_1h"] - df["stage_change_3h"]
    df["stage_accel_3_6"] = df["stage_change_3h"] - df["stage_change_6h"]
    df["stage_accel_6_24"] = df["stage_change_6h"] - df["stage_change_24h"]

    # Relative hydrologic context with safe division
    df["stage_relative_to_roll_max_24h"] = safe_divide(df["stage_now"], df["stage_roll_max_24h"])
    df["discharge_relative_to_roll_mean_24h"] = safe_divide(df["discharge_now"], df["discharge_roll_mean_24h"])

    # Interaction features
    df["rain_3d_x_stage_ratio"] = df["rain_3d"] * df["stage_to_threshold_ratio"]
    df["rain_7d_x_near_threshold"] = df["rain_7d"] * df["near_threshold_flag"]
    df["stage_change_6h_x_threshold_gap"] = df["stage_change_6h"] * df["threshold_gap"]

    # Replace infinities if any still slipped through
    df = df.replace([np.inf, -np.inf], np.nan)

    df = df.sort_values(["site_id", "timestamp"]).reset_index(drop=True)
    df.to_csv(output_path, index=False)

    print("✅ Feature upgrade for HGB completed successfully.")
    print(f"Saved to: {output_path}")
    print(f"Rows: {len(df)}")
    print(f"Unique sites: {df['site_id'].nunique()}")


if __name__ == "__main__":
    main()