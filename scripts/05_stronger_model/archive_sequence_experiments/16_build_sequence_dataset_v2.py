from pathlib import Path
import numpy as np
import pandas as pd


SEQ_LEN = 96
ANCHOR_MINUTE = 0


def normalize_site_id(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(".0", "", regex=False)
        .str.zfill(8)
    )


def create_time_splits(df: pd.DataFrame):
    unique_times = pd.Series(df["timestamp"].sort_values().unique())
    n_times = len(unique_times)

    train_end_idx = int(n_times * 0.70)
    val_end_idx = int(n_times * 0.85)

    train_end_time = unique_times.iloc[train_end_idx - 1]
    val_end_time = unique_times.iloc[val_end_idx - 1]

    df = df.copy()
    df["data_split"] = np.where(
        df["timestamp"] <= train_end_time,
        "train",
        np.where(df["timestamp"] <= val_end_time, "validation", "test"),
    )
    return df, train_end_time, val_end_time


def safe_diff(series: pd.Series) -> np.ndarray:
    return series.diff().fillna(0.0).to_numpy(dtype=np.float32)


def build_site_sequences(site_df: pd.DataFrame):
    site_df = site_df.sort_values("timestamp").reset_index(drop=True).copy()
    anchor_mask = site_df["timestamp"].dt.minute.eq(ANCHOR_MINUTE)
    anchor_indices = np.flatnonzero(anchor_mask.to_numpy())

    X_seq_list = []
    X_static_list = []
    y_list = []
    meta_rows = []

    for idx in anchor_indices:
        if idx < SEQ_LEN - 1:
            continue

        row = site_df.iloc[idx]

        if pd.isna(row["label_exceed_24h"]):
            continue
        if pd.isna(row["stage_now"]):
            continue
        if pd.isna(row["target_threshold_ft"]):
            continue

        hist = site_df.iloc[idx - SEQ_LEN + 1 : idx + 1].copy()

        stage_seq_s = pd.to_numeric(hist["stage_now"], errors="coerce")
        discharge_seq_s = pd.to_numeric(hist["discharge_now"], errors="coerce")

        stage_seq = stage_seq_s.fillna(0.0).to_numpy(dtype=np.float32)
        discharge_missing_flag = discharge_seq_s.isna().astype(np.float32).to_numpy()
        discharge_seq = discharge_seq_s.fillna(0.0).to_numpy(dtype=np.float32)

        stage_ffill = stage_seq_s.ffill().fillna(0.0)
        discharge_ffill = discharge_seq_s.ffill().fillna(0.0)

        delta_stage = safe_diff(stage_ffill)
        delta_discharge = safe_diff(discharge_ffill)

        delta_minutes = (
            hist["timestamp"]
            .diff()
            .dt.total_seconds()
            .div(60)
            .fillna(0.0)
            .to_numpy(dtype=np.float32)
        )

        seq = np.stack(
            [
                stage_seq,
                discharge_seq,
                delta_minutes,
                discharge_missing_flag,
                delta_stage,
                delta_discharge,
            ],
            axis=1,
        )  # (SEQ_LEN, 6)

        static_cols = [
            "target_threshold_ft",
            "stage_to_threshold_ratio",
            "threshold_gap",
            "rain_1d",
            "rain_3d",
            "rain_7d",
            "rain_14d",
            "rainy_days_count_7d",
            "near_threshold_flag",
            "has_weather_context",
        ]

        static_vals = []
        for col in static_cols:
            val = pd.to_numeric(row.get(col, np.nan), errors="coerce")
            static_vals.append(np.nan if pd.isna(val) else float(val))

        X_seq_list.append(seq.astype(np.float32))
        X_static_list.append(np.array(static_vals, dtype=np.float32))
        y_list.append(int(row["label_exceed_24h"]))

        meta_rows.append(
            {
                "site_id": row["site_id"],
                "timestamp": row["timestamp"],
                "data_split": row["data_split"],
                "label_exceed_24h": int(row["label_exceed_24h"]),
            }
        )

    if not X_seq_list:
        return None

    return {
        "X_seq": np.stack(X_seq_list),
        "X_static": np.stack(X_static_list),
        "y": np.array(y_list, dtype=np.int64),
        "meta": pd.DataFrame(meta_rows),
    }


def concat_parts(parts):
    return {
        "X_seq": np.concatenate([p["X_seq"] for p in parts], axis=0),
        "X_static": np.concatenate([p["X_static"] for p in parts], axis=0),
        "y": np.concatenate([p["y"] for p in parts], axis=0),
        "meta": pd.concat([p["meta"] for p in parts], ignore_index=True),
    }


def print_split_summary(name, X_seq, X_static, y):
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    print(f"{name}:")
    print(f"  samples: {len(y)}")
    print(f"  positives: {pos}")
    print(f"  negatives: {neg}")
    print(f"  X_seq shape: {X_seq.shape}")
    print(f"  X_static shape: {X_static.shape}")


def main():
    project_root = Path(__file__).resolve().parents[2]
    input_path = project_root / "data" / "processed" / "master_dataset_v2.csv"

    output_dir = project_root / "data" / "processed" / "sequence_v2"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Reading master_dataset_v2.csv ...")
    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    numeric_cols = [
        "stage_now",
        "discharge_now",
        "target_threshold_ft",
        "label_exceed_24h",
        "stage_to_threshold_ratio",
        "threshold_gap",
        "rain_1d",
        "rain_3d",
        "rain_7d",
        "rain_14d",
        "rainy_days_count_7d",
        "near_threshold_flag",
        "has_weather_context",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["site_id", "timestamp"]).copy()
    df = df.sort_values(["site_id", "timestamp"]).reset_index(drop=True)

    print("Creating time splits ...")
    df, train_end_time, val_end_time = create_time_splits(df)
    print(f"Train end time: {train_end_time}")
    print(f"Validation end time: {val_end_time}")

    print("Building sequences site by site ...")
    all_parts = []
    for i, (site_id, site_df) in enumerate(df.groupby("site_id", group_keys=False), start=1):
        print(f"[{i}] Processing site {site_id} ...")
        part = build_site_sequences(site_df)
        if part is not None:
            all_parts.append(part)

    if not all_parts:
        raise ValueError("No sequences were built.")

    merged = concat_parts(all_parts)

    train_mask = merged["meta"]["data_split"].eq("train").to_numpy()
    val_mask = merged["meta"]["data_split"].eq("validation").to_numpy()
    test_mask = merged["meta"]["data_split"].eq("test").to_numpy()

    splits = {
        "train": (
            merged["X_seq"][train_mask],
            merged["X_static"][train_mask],
            merged["y"][train_mask],
            merged["meta"].loc[train_mask].reset_index(drop=True),
        ),
        "validation": (
            merged["X_seq"][val_mask],
            merged["X_static"][val_mask],
            merged["y"][val_mask],
            merged["meta"].loc[val_mask].reset_index(drop=True),
        ),
        "test": (
            merged["X_seq"][test_mask],
            merged["X_static"][test_mask],
            merged["y"][test_mask],
            merged["meta"].loc[test_mask].reset_index(drop=True),
        ),
    }

    for split_name, (X_seq, X_static, y, meta) in splits.items():
        np.savez_compressed(output_dir / f"{split_name}_sequence_v2.npz", X_seq=X_seq, X_static=X_static, y=y)
        meta.to_csv(output_dir / f"{split_name}_sequence_v2_meta.csv", index=False)

    print("\n✅ Sequence dataset v2 built successfully.")
    print_split_summary("Train", *splits["train"][:3])
    print_split_summary("Validation", *splits["validation"][:3])
    print_split_summary("Test", *splits["test"][:3])
    print("\nStatic feature order:")
    print([
        "target_threshold_ft",
        "stage_to_threshold_ratio",
        "threshold_gap",
        "rain_1d",
        "rain_3d",
        "rain_7d",
        "rain_14d",
        "rainy_days_count_7d",
        "near_threshold_flag",
        "has_weather_context",
    ])


if __name__ == "__main__":
    main()