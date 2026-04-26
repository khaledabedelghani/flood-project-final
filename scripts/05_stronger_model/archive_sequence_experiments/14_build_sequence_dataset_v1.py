from pathlib import Path
import numpy as np
import pandas as pd


SEQ_LEN = 96  # آخر 96 observations
ANCHOR_MINUTE = 0  # hourly decision anchors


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


def build_site_sequences(site_df: pd.DataFrame):
    site_df = site_df.sort_values("timestamp").reset_index(drop=True).copy()

    # only anchor rows on the hour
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

        # essential target filters
        if pd.isna(row["label_exceed_24h"]):
            continue
        if pd.isna(row["stage_now"]):
            continue
        if pd.isna(row["target_threshold_ft"]):
            continue

        hist = site_df.iloc[idx - SEQ_LEN + 1 : idx + 1].copy()

        # sequence channels
        stage_seq = pd.to_numeric(hist["stage_now"], errors="coerce").to_numpy(dtype=np.float32)

        discharge_seq = pd.to_numeric(hist["discharge_now"], errors="coerce")
        discharge_missing_flag = discharge_seq.isna().astype(np.float32).to_numpy()
        discharge_seq_filled = discharge_seq.fillna(0.0).to_numpy(dtype=np.float32)

        delta_minutes = (
            hist["timestamp"].diff().dt.total_seconds().div(60).fillna(0.0).to_numpy(dtype=np.float32)
        )

        seq = np.stack(
            [
                stage_seq,
                discharge_seq_filled,
                delta_minutes,
                discharge_missing_flag,
            ],
            axis=1,
        )  # shape: (SEQ_LEN, 4)

        # static context from anchor row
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

        static_arr = np.array(static_vals, dtype=np.float32)

        X_seq_list.append(seq)
        X_static_list.append(static_arr)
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
        "X_seq": np.stack(X_seq_list).astype(np.float32),
        "X_static": np.stack(X_static_list).astype(np.float32),
        "y": np.array(y_list, dtype=np.int64),
        "meta": pd.DataFrame(meta_rows),
    }


def concat_parts(parts):
    seqs = [p["X_seq"] for p in parts]
    statics = [p["X_static"] for p in parts]
    ys = [p["y"] for p in parts]
    metas = [p["meta"] for p in parts]

    return {
        "X_seq": np.concatenate(seqs, axis=0),
        "X_static": np.concatenate(statics, axis=0),
        "y": np.concatenate(ys, axis=0),
        "meta": pd.concat(metas, ignore_index=True),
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


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    input_path = project_root / "data" / "processed" / "master_dataset_v2.csv"

    output_dir = project_root / "data" / "processed" / "sequence_v1"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_npz = output_dir / "train_sequence_v1.npz"
    val_npz = output_dir / "validation_sequence_v1.npz"
    test_npz = output_dir / "test_sequence_v1.npz"

    train_meta_path = output_dir / "train_sequence_v1_meta.csv"
    val_meta_path = output_dir / "validation_sequence_v1_meta.csv"
    test_meta_path = output_dir / "test_sequence_v1_meta.csv"

    print("Reading master_dataset_v2.csv ...")
    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    # numeric conversion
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

    X_seq_train = merged["X_seq"][train_mask]
    X_static_train = merged["X_static"][train_mask]
    y_train = merged["y"][train_mask]
    meta_train = merged["meta"].loc[train_mask].reset_index(drop=True)

    X_seq_val = merged["X_seq"][val_mask]
    X_static_val = merged["X_static"][val_mask]
    y_val = merged["y"][val_mask]
    meta_val = merged["meta"].loc[val_mask].reset_index(drop=True)

    X_seq_test = merged["X_seq"][test_mask]
    X_static_test = merged["X_static"][test_mask]
    y_test = merged["y"][test_mask]
    meta_test = merged["meta"].loc[test_mask].reset_index(drop=True)

    print("Saving .npz files ...")
    np.savez_compressed(train_npz, X_seq=X_seq_train, X_static=X_static_train, y=y_train)
    np.savez_compressed(val_npz, X_seq=X_seq_val, X_static=X_static_val, y=y_val)
    np.savez_compressed(test_npz, X_seq=X_seq_test, X_static=X_static_test, y=y_test)

    meta_train.to_csv(train_meta_path, index=False)
    meta_val.to_csv(val_meta_path, index=False)
    meta_test.to_csv(test_meta_path, index=False)

    print("\n✅ Sequence dataset v1 built successfully.")
    print(f"Saved train npz to: {train_npz}")
    print(f"Saved validation npz to: {val_npz}")
    print(f"Saved test npz to: {test_npz}")

    print_split_summary("Train", X_seq_train, X_static_train, y_train)
    print_split_summary("Validation", X_seq_val, X_static_val, y_val)
    print_split_summary("Test", X_seq_test, X_static_test, y_test)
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