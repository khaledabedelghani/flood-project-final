from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd


def normalize_site_id(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(".0", "", regex=False)
        .str.zfill(8)
    )


def filter_valid_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=[
        "site_id", "timestamp", "stage_now", "target_threshold_ft", "label_exceed_24h"
    ]).copy()

    df["has_full_lag_history"] = pd.to_numeric(df["has_full_lag_history"], errors="coerce")
    df["has_weather_context"] = pd.to_numeric(df["has_weather_context"], errors="coerce")

    df = df[df["has_full_lag_history"] == 1].copy()
    df = df[df["has_weather_context"] == 1].copy()
    df = df[df["label_exceed_24h"].isin([0, 1])].copy()

    return df.sort_values(["site_id", "timestamp"]).reset_index(drop=True)


def create_time_splits(df: pd.DataFrame):
    unique_times = pd.Series(df["timestamp"].sort_values().unique())
    n_times = len(unique_times)

    train_end_idx = int(n_times * 0.70)
    val_end_idx = int(n_times * 0.85)

    train_end_time = unique_times.iloc[train_end_idx - 1]
    val_end_time = unique_times.iloc[val_end_idx - 1]

    train_df = df[df["timestamp"] <= train_end_time].copy()
    val_df = df[(df["timestamp"] > train_end_time) & (df["timestamp"] <= val_end_time)].copy()
    test_df = df[df["timestamp"] > val_end_time].copy()

    return train_df, val_df, test_df


def add_region_dummies(df: pd.DataFrame) -> pd.DataFrame:
    region_dummies = pd.get_dummies(df["region"], prefix="region", dtype=int)
    return pd.concat([df, region_dummies], axis=1)


def build_calibration_df(df: pd.DataFrame, model, feature_cols: list[str]) -> pd.DataFrame:
    out = df.copy()

    missing = [c for c in feature_cols if c not in out.columns]
    if missing:
        raise ValueError(f"Missing model feature columns in calibration input: {missing}")

    X = out[feature_cols].copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    out["hgb_score"] = model.predict_proba(X)[:, 1]

    keep_cols = [
        "site_id",
        "timestamp",
        "region",
        "label_exceed_24h",
        "hgb_score",
        "stage_to_threshold_ratio",
        "threshold_gap",
        "near_threshold_flag",
        "rain_3d",
        "rain_7d",
        "stage_change_6h",
        "stage_accel_3_6",
        "weather_quality_is_high",
        "weather_quality_is_medium",
    ]

    existing_keep_cols = [c for c in keep_cols if c in out.columns]
    out = out[existing_keep_cols].copy()
    out = add_region_dummies(out)

    return out


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]

    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"

    input_path = processed_dir / "master_dataset_v2.csv"
    model_path = models_dir / "hgb_v2_candidate.joblib"
    config_path = models_dir / "hgb_v2_candidate_config.json"

    train_out = processed_dir / "train_calibration_dataset_v1.csv"
    val_out = processed_dir / "validation_calibration_dataset_v1.csv"
    test_out = processed_dir / "test_calibration_dataset_v1.csv"

    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    # convert obvious numeric columns if present
    numeric_cols = [
        "stage_now", "discharge_now", "target_threshold_ft", "future_max_stage_24h",
        "label_exceed_24h", "has_full_lag_history", "has_weather_context", "has_discharge_now",
        "stage_lag_1h", "stage_lag_3h", "stage_lag_6h", "stage_lag_12h", "stage_lag_24h",
        "discharge_lag_1h", "discharge_lag_6h", "discharge_lag_24h",
        "stage_roll_mean_3h", "stage_roll_mean_6h", "stage_roll_mean_24h",
        "stage_roll_max_6h", "stage_roll_max_24h", "stage_roll_std_24h",
        "discharge_roll_mean_24h", "stage_change_1h", "stage_change_3h",
        "stage_change_6h", "stage_change_24h", "discharge_change_3h", "discharge_change_24h",
        "rain_1d", "rain_3d", "rain_7d", "rain_14d", "rainy_days_count_7d",
        "stage_to_threshold_ratio", "threshold_gap", "near_threshold_flag",
        "month", "day_of_year",
        "weather_quality_is_high", "weather_quality_is_medium",
        "stage_accel_1_3", "stage_accel_3_6", "stage_accel_6_24",
        "stage_relative_to_roll_max_24h", "discharge_relative_to_roll_mean_24h",
        "rain_3d_x_stage_ratio", "rain_7d_x_near_threshold", "stage_change_6h_x_threshold_gap",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = filter_valid_rows(df)
    train_df, val_df, test_df = create_time_splits(df)

    model = joblib.load(model_path)

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    feature_cols = config["feature_cols"]

    train_cal = build_calibration_df(train_df, model, feature_cols)
    val_cal = build_calibration_df(val_df, model, feature_cols)
    test_cal = build_calibration_df(test_df, model, feature_cols)

    train_cal.to_csv(train_out, index=False)
    val_cal.to_csv(val_out, index=False)
    test_cal.to_csv(test_out, index=False)

    print("✅ HGB calibration input datasets built successfully.")
    print(f"Train calibration dataset: {train_out}")
    print(f"Validation calibration dataset: {val_out}")
    print(f"Test calibration dataset: {test_out}")
    print("\nRows summary:")
    print(f"Train rows: {len(train_cal)}")
    print(f"Validation rows: {len(val_cal)}")
    print(f"Test rows: {len(test_cal)}")
    print("\nCalibration columns:")
    print(train_cal.columns.tolist())


if __name__ == "__main__":
    main()