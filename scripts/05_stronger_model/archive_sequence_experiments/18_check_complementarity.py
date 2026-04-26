from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from catboost import CatBoostClassifier


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 512


def log(msg: str):
    print(msg, flush=True)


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


def prepare_cat_frames(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, cat_feature_cols: list[str]):
    train_cat = train_df[cat_feature_cols].copy()
    val_cat = val_df[cat_feature_cols].copy()
    test_cat = test_df[cat_feature_cols].copy()

    for col in ["site_id", "region", "weather_quality_label", "state"]:
        if col in train_cat.columns:
            train_cat[col] = train_cat[col].astype(str).fillna("missing")
            val_cat[col] = val_cat[col].astype(str).fillna("missing")
            test_cat[col] = test_cat[col].astype(str).fillna("missing")

    return train_cat, val_cat, test_cat


def prepare_xgb_matrices(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
    excluded = {
        "site_name", "river_name",
        "weather_station_id", "weather_station_name",
        "timestamp", "weather_ref_date",
        "future_max_stage_24h", "label_exceed_24h",
        "notes", "nwps_id", "data_split"
    }

    feature_cols = [c for c in train_df.columns if c not in excluded]
    categorical_cols = [c for c in ["site_id", "region", "weather_quality_label", "state"] if c in feature_cols]

    X_train_raw = train_df[feature_cols].copy()
    X_val_raw = val_df[feature_cols].copy()
    X_test_raw = test_df[feature_cols].copy()

    for col in categorical_cols:
        X_train_raw[col] = X_train_raw[col].astype(str).fillna("missing")
        X_val_raw[col] = X_val_raw[col].astype(str).fillna("missing")
        X_test_raw[col] = X_test_raw[col].astype(str).fillna("missing")

    X_train = pd.get_dummies(X_train_raw, columns=categorical_cols, dummy_na=False)
    X_val = pd.get_dummies(X_val_raw, columns=categorical_cols, dummy_na=False)
    X_test = pd.get_dummies(X_test_raw, columns=categorical_cols, dummy_na=False)

    X_val = X_val.reindex(columns=X_train.columns, fill_value=0)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    keep_cols = [c for c in X_train.columns if X_train[c].notna().sum() > 0]
    X_train = X_train[keep_cols].copy()
    X_val = X_val[keep_cols].copy()
    X_test = X_test[keep_cols].copy()

    for frame in [X_train, X_val, X_test]:
        for col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame.replace([np.inf, -np.inf], np.nan, inplace=True)

    return X_train, X_val, X_test


class SequenceDataset(Dataset):
    def __init__(self, npz_path: Path):
        data = np.load(npz_path)
        self.X_seq = data["X_seq"].astype(np.float32)
        self.X_static = data["X_static"].astype(np.float32)
        self.y = data["y"].astype(np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X_seq[idx]),
            torch.from_numpy(self.X_static[idx]),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )


class SequenceCNNv2(nn.Module):
    def __init__(self, seq_channels: int, static_dim: int):
        super().__init__()

        self.seq_branch = nn.Sequential(
            nn.Conv1d(seq_channels, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(32),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2),
            nn.Dropout(0.10),

            nn.Conv1d(64, 96, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(96),

            nn.Conv1d(96, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.MaxPool1d(2),
            nn.Dropout(0.15),

            nn.Conv1d(128, 160, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(160),
            nn.AdaptiveAvgPool1d(1),
        )

        self.static_branch = nn.Sequential(
            nn.Linear(static_dim, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.10),
        )

        self.head = nn.Sequential(
            nn.Linear(160 + 32, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.20),
            nn.Linear(128, 48),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(48, 1),
        )

    def forward(self, x_seq, x_static):
        x_seq = x_seq.transpose(1, 2)
        seq_feat = self.seq_branch(x_seq).squeeze(-1)
        static_feat = self.static_branch(x_static)
        fused = torch.cat([seq_feat, static_feat], dim=1)
        return self.head(fused).squeeze(1)


def get_sequence_scores(model, loader):
    model.eval()
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for x_seq, x_static, y in loader:
            x_seq = x_seq.to(DEVICE)
            x_static = x_static.to(DEVICE)
            logits = model(x_seq, x_static)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_targets.append(y.numpy())

    return np.concatenate(all_probs), np.concatenate(all_targets)


def attach_scores(meta_df: pd.DataFrame, score_df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    out = meta_df.copy()
    out["site_id"] = normalize_site_id(out["site_id"])
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce", utc=True)

    score_df = score_df.copy()
    score_df["site_id"] = normalize_site_id(score_df["site_id"])
    score_df["timestamp"] = pd.to_datetime(score_df["timestamp"], errors="coerce", utc=True)

    merged = out.merge(
        score_df[["site_id", "timestamp", score_col]],
        on=["site_id", "timestamp"],
        how="left",
        validate="one_to_one",
    )

    missing = int(merged[score_col].isna().sum())
    if missing > 0:
        raise ValueError(f"{missing} rows did not find matching {score_col} values.")

    return merged


def summarize_complementarity(df: pd.DataFrame, split_name: str) -> dict:
    y = df["label_exceed_24h"].astype(int)
    ens = df["ens_pred"].astype(int)
    seq = df["seq_pred"].astype(int)

    both_correct = int(((ens == y) & (seq == y)).sum())
    both_wrong = int(((ens != y) & (seq != y)).sum())
    ens_only_correct = int(((ens == y) & (seq != y)).sum())
    seq_only_correct = int(((ens != y) & (seq == y)).sum())

    positives = y == 1
    negatives = y == 0

    ens_fn = (positives & (ens == 0))
    seq_fn = (positives & (seq == 0))
    ens_fp = (negatives & (ens == 1))
    seq_fp = (negatives & (seq == 1))

    fn_both = int((ens_fn & seq_fn).sum())
    fn_ens_only = int((ens_fn & ~seq_fn).sum())
    fn_seq_only = int((seq_fn & ~ens_fn).sum())

    fp_both = int((ens_fp & seq_fp).sum())
    fp_ens_only = int((ens_fp & ~seq_fp).sum())
    fp_seq_only = int((seq_fp & ~ens_fp).sum())

    disagreement = int((ens != seq).sum())
    total = int(len(df))

    useful_complementarity = seq_only_correct + ens_only_correct
    overlap_wrong = both_wrong

    return {
        "split": split_name,
        "rows": total,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "ensemble_only_correct": ens_only_correct,
        "sequence_only_correct": seq_only_correct,
        "disagreement_count": disagreement,
        "fn_both": fn_both,
        "fn_ensemble_only": fn_ens_only,
        "fn_sequence_only": fn_seq_only,
        "fp_both": fp_both,
        "fp_ensemble_only": fp_ens_only,
        "fp_sequence_only": fp_seq_only,
        "unique_correct_total": useful_complementarity,
        "overlap_wrong_total": overlap_wrong,
    }


def print_interpretation(summary_df: pd.DataFrame):
    print("\nInterpretation:", flush=True)
    for _, row in summary_df.iterrows():
        unique_correct = row["unique_correct_total"]
        overlap_wrong = row["overlap_wrong_total"]
        fn_ens_only = row["fn_ensemble_only"]
        fn_seq_only = row["fn_sequence_only"]

        print(f"\n[{row['split']}]", flush=True)
        print(
            f"- Ensemble-only correct: {row['ensemble_only_correct']}"
            f" | Sequence-only correct: {row['sequence_only_correct']}",
            flush=True
        )
        print(
            f"- FN fixed by sequence only: {fn_ens_only}"
            f" | FN fixed by ensemble only: {fn_seq_only}",
            flush=True
        )
        print(
            f"- Both wrong: {overlap_wrong}"
            f" | Disagreement count: {row['disagreement_count']}",
            flush=True
        )

        if unique_correct > overlap_wrong * 0.25:
            print("- Signal suggests meaningful complementarity.", flush=True)
        else:
            print("- Signal suggests limited complementarity.", flush=True)

        if fn_ens_only > 0 and fn_seq_only > 0:
            print("- Both models recover positives missed by the other.", flush=True)
        elif fn_ens_only > 0:
            print("- Sequence recovers some positives missed by ensemble.", flush=True)
        elif fn_seq_only > 0:
            print("- Ensemble recovers some positives missed by sequence.", flush=True)
        else:
            print("- Little evidence that one fixes the other's false negatives.", flush=True)


def main():
    project_root = Path(__file__).resolve().parents[2]
    input_path = project_root / "data" / "processed" / "master_dataset_v2.csv"
    models_dir = project_root / "models"
    results_dir = project_root / "data" / "results"
    seq_dir = project_root / "data" / "processed" / "sequence_v2"

    results_dir.mkdir(parents=True, exist_ok=True)

    log("Reading master_dataset_v2.csv ...")
    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    for col in ["site_id", "region", "weather_quality_label", "state"]:
        if col in df.columns:
            df[col] = df[col].astype(str).fillna("missing")

    skip_cols = {
        "site_id", "site_name", "river_name", "state", "region",
        "weather_station_id", "weather_station_name", "weather_quality_label",
        "timestamp", "weather_ref_date", "notes", "nwps_id"
    }
    for col in df.columns:
        if col not in skip_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = filter_valid_rows(df)
    train_df, val_df, test_df = create_time_splits(df)

    # sequence meta
    val_seq_meta = pd.read_csv(seq_dir / "validation_sequence_v2_meta.csv", dtype={"site_id": str})
    test_seq_meta = pd.read_csv(seq_dir / "test_sequence_v2_meta.csv", dtype={"site_id": str})

    # CatBoost full-split scores
    log("Loading CatBoost ...")
    cat_model = CatBoostClassifier()
    cat_model.load_model(str(models_dir / "catboost_v1_candidate.cbm"))
    with open(models_dir / "catboost_v1_candidate_config.json", "r", encoding="utf-8") as f:
        cat_config = json.load(f)
    cat_feature_cols = cat_config["feature_cols"]

    _, val_cat, test_cat = prepare_cat_frames(train_df, val_df, test_df, cat_feature_cols)
    cat_val_df = val_df[["site_id", "timestamp"]].copy()
    cat_val_df["cat_score"] = cat_model.predict_proba(val_cat)[:, 1]
    cat_test_df = test_df[["site_id", "timestamp"]].copy()
    cat_test_df["cat_score"] = cat_model.predict_proba(test_cat)[:, 1]

    # XGBoost full-split scores
    log("Loading XGBoost ...")
    xgb_model = joblib.load(models_dir / "xgboost_v1_candidate.joblib")
    _, X_val_xgb, X_test_xgb = prepare_xgb_matrices(train_df, val_df, test_df)
    xgb_val_df = val_df[["site_id", "timestamp"]].copy()
    xgb_val_df["xgb_score"] = xgb_model.predict_proba(X_val_xgb)[:, 1]
    xgb_test_df = test_df[["site_id", "timestamp"]].copy()
    xgb_test_df["xgb_score"] = xgb_model.predict_proba(X_test_xgb)[:, 1]

    # align tabular scores to sequence anchors
    log("Aligning tabular ensemble scores to sequence anchors ...")
    val_aligned = attach_scores(val_seq_meta, cat_val_df, "cat_score")
    val_aligned = attach_scores(val_aligned, xgb_val_df, "xgb_score")
    test_aligned = attach_scores(test_seq_meta, cat_test_df, "cat_score")
    test_aligned = attach_scores(test_aligned, xgb_test_df, "xgb_score")

    val_aligned["ens_score"] = 0.6 * val_aligned["cat_score"] + 0.4 * val_aligned["xgb_score"]
    test_aligned["ens_score"] = 0.6 * test_aligned["cat_score"] + 0.4 * test_aligned["xgb_score"]

    # sequence scores
    log("Loading Sequence CNN v2 ...")
    seq_state = torch.load(models_dir / "sequence_cnn_v2.pt", map_location=DEVICE)
    seq_model = SequenceCNNv2(seq_channels=6, static_dim=10).to(DEVICE)
    seq_model.load_state_dict(seq_state["model_state_dict"])

    val_loader = DataLoader(SequenceDataset(seq_dir / "validation_sequence_v2_prepared.npz"), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(SequenceDataset(seq_dir / "test_sequence_v2_prepared.npz"), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    seq_val_scores, _ = get_sequence_scores(seq_model, val_loader)
    seq_test_scores, _ = get_sequence_scores(seq_model, test_loader)

    if len(seq_val_scores) != len(val_aligned):
        raise ValueError(f"Validation mismatch: seq={len(seq_val_scores)} vs aligned={len(val_aligned)}")
    if len(seq_test_scores) != len(test_aligned):
        raise ValueError(f"Test mismatch: seq={len(seq_test_scores)} vs aligned={len(test_aligned)}")

    val_aligned["seq_score"] = seq_val_scores
    test_aligned["seq_score"] = seq_test_scores

    # use fixed best thresholds from previous runs
    ensemble_threshold = 0.805
    sequence_threshold = 0.77

    val_aligned["ens_pred"] = (val_aligned["ens_score"] >= ensemble_threshold).astype(int)
    val_aligned["seq_pred"] = (val_aligned["seq_score"] >= sequence_threshold).astype(int)

    test_aligned["ens_pred"] = (test_aligned["ens_score"] >= ensemble_threshold).astype(int)
    test_aligned["seq_pred"] = (test_aligned["seq_score"] >= sequence_threshold).astype(int)

    val_summary = summarize_complementarity(val_aligned, "validation")
    test_summary = summarize_complementarity(test_aligned, "test")

    summary_df = pd.DataFrame([val_summary, test_summary])

    val_aligned.to_csv(results_dir / "complementarity_validation_rows.csv", index=False)
    test_aligned.to_csv(results_dir / "complementarity_test_rows.csv", index=False)
    summary_df.to_csv(results_dir / "complementarity_summary.csv", index=False)

    print("\n✅ Complementarity check completed.", flush=True)
    print(f"Saved summary to: {results_dir / 'complementarity_summary.csv'}", flush=True)
    print(f"Saved validation rows to: {results_dir / 'complementarity_validation_rows.csv'}", flush=True)
    print(f"Saved test rows to: {results_dir / 'complementarity_test_rows.csv'}", flush=True)

    print("\nSummary table:", flush=True)
    print(summary_df.to_string(index=False), flush=True)

    print_interpretation(summary_df)


if __name__ == "__main__":
    main()