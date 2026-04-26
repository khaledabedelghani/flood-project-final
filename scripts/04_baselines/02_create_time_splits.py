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
    input_path = project_root / "data" / "processed" / "master_dataset_v1_filtered.csv"

    processed_dir = project_root / "data" / "processed"
    train_path = processed_dir / "train_dataset_v1.csv"
    val_path = processed_dir / "validation_dataset_v1.csv"
    test_path = processed_dir / "test_dataset_v1.csv"

    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    df = df.dropna(subset=["timestamp"]).sort_values(["timestamp", "site_id"]).reset_index(drop=True)

    unique_times = pd.Series(df["timestamp"].sort_values().unique())
    n_times = len(unique_times)

    train_end_idx = int(n_times * 0.70)
    val_end_idx = int(n_times * 0.85)

    train_end_time = unique_times.iloc[train_end_idx - 1]
    val_end_time = unique_times.iloc[val_end_idx - 1]

    train_df = df[df["timestamp"] <= train_end_time].copy()
    val_df = df[(df["timestamp"] > train_end_time) & (df["timestamp"] <= val_end_time)].copy()
    test_df = df[df["timestamp"] > val_end_time].copy()

    train_df["data_split"] = "train"
    val_df["data_split"] = "validation"
    test_df["data_split"] = "test"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("✅ Time splits created successfully.")
    print(f"Train saved to: {train_path}")
    print(f"Validation saved to: {val_path}")
    print(f"Test saved to: {test_path}")

    print("\nSplit summary:")
    print(f"Train rows: {len(train_df)}")
    print(f"Validation rows: {len(val_df)}")
    print(f"Test rows: {len(test_df)}")

    print("\nTime boundaries:")
    print(f"Train end time: {train_end_time}")
    print(f"Validation end time: {val_end_time}")
    print(f"Test start time: {test_df['timestamp'].min() if len(test_df) else 'N/A'}")


if __name__ == "__main__":
    main()