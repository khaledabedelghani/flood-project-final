from pathlib import Path
import json
import pandas as pd


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"site_id": str})
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    return df


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    processed_dir = project_root / "data" / "processed"

    train_path = processed_dir / "train_dataset_v1.csv"
    val_path = processed_dir / "validation_dataset_v1.csv"
    test_path = processed_dir / "test_dataset_v1.csv"

    feature_list_path = processed_dir / "model_feature_list_v1.json"
    train_out = processed_dir / "train_model_dataset_v1.csv"
    val_out = processed_dir / "validation_model_dataset_v1.csv"
    test_out = processed_dir / "test_model_dataset_v1.csv"

    train_df = load_dataset(train_path)
    val_df = load_dataset(val_path)
    test_df = load_dataset(test_path)

    feature_cols = [
        "stage_now",
        "discharge_now",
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
        "month",
        "day_of_year",
        "has_discharge_now",
    ]

    target_col = "label_exceed_24h"

    # ensure columns exist
    required_cols = set(feature_cols + [target_col])
    for name, df in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in {name} dataset: {missing}")

    # save feature list
    with open(feature_list_path, "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)

    keep_cols = ["site_id", "timestamp", target_col] + feature_cols

    train_model = train_df[keep_cols].copy()
    val_model = val_df[keep_cols].copy()
    test_model = test_df[keep_cols].copy()

    train_model.to_csv(train_out, index=False)
    val_model.to_csv(val_out, index=False)
    test_model.to_csv(test_out, index=False)

    print("✅ Model matrices prepared successfully.")
    print(f"Feature list saved to: {feature_list_path}")
    print(f"Train model dataset: {train_out}")
    print(f"Validation model dataset: {val_out}")
    print(f"Test model dataset: {test_out}")

    print("\nRows summary:")
    print(f"Train rows: {len(train_model)}")
    print(f"Validation rows: {len(val_model)}")
    print(f"Test rows: {len(test_model)}")
    print(f"Number of model features: {len(feature_cols)}")


if __name__ == "__main__":
    main()