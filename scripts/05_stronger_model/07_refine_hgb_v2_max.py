from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight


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


def build_pipeline(params: dict) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", HistGradientBoostingClassifier(
                learning_rate=params["learning_rate"],
                max_depth=params["max_depth"],
                max_iter=params["max_iter"],
                min_samples_leaf=params["min_samples_leaf"],
                l2_regularization=params["l2_regularization"],
                max_leaf_nodes=params["max_leaf_nodes"],
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=20,
                random_state=42,
            )),
        ]
    )


def threshold_search(y_true: pd.Series, y_score: np.ndarray, precision_floor: float = 0.80):
    candidates = []

    for threshold in np.arange(0.50, 0.951, 0.01):
        y_pred = (y_score >= threshold).astype(int)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        candidates.append({
            "threshold": float(round(threshold, 2)),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    cand_df = pd.DataFrame(candidates)

    floor_df = cand_df[cand_df["precision"] >= precision_floor].copy()

    if not floor_df.empty:
        best_row = floor_df.sort_values(
            ["f1", "recall", "precision"],
            ascending=False
        ).iloc[0]
    else:
        best_row = cand_df.sort_values(
            ["f1", "precision", "recall"],
            ascending=False
        ).iloc[0]

    return best_row["threshold"], best_row["precision"], best_row["recall"], best_row["f1"]


def evaluate_split(df: pd.DataFrame, model: Pipeline, feature_cols: list[str], split_name: str, threshold: float):
    X = df[feature_cols]
    y_true = df["label_exceed_24h"].astype(int)

    y_score = model.predict_proba(X)[:, 1]
    y_pred = (y_score >= threshold).astype(int)

    return {
        "split": split_name,
        "threshold": threshold,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, y_score),
        "roc_auc": roc_auc_score(y_true, y_score),
        "positive_predictions": int(y_pred.sum()),
        "positive_true": int(y_true.sum()),
        "rows": int(len(df)),
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    input_path = project_root / "data" / "processed" / "master_dataset_v2.csv"
    results_dir = project_root / "data" / "results"
    models_dir = project_root / "models"

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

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

    feature_cols = [
        c for c in train_df.columns
        if c not in [
            "site_id", "site_name", "river_name", "state", "region",
            "weather_station_id", "weather_station_name", "weather_quality_label",
            "timestamp", "weather_ref_date",
            "future_max_stage_24h", "label_exceed_24h", "data_split",
            "notes", "nwps_id"
        ]
    ]

    # Drop totally empty columns in train
    non_empty_feature_cols = []
    dropped_all_nan = []
    for col in feature_cols:
        if train_df[col].notna().sum() == 0:
            dropped_all_nan.append(col)
        else:
            non_empty_feature_cols.append(col)
    feature_cols = non_empty_feature_cols

    X_train = train_df[feature_cols]
    y_train = train_df["label_exceed_24h"].astype(int)
    X_val = val_df[feature_cols]
    y_val = val_df["label_exceed_24h"].astype(int)

    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)

    configs = [
        {"name": "cfg_a", "learning_rate": 0.03, "max_depth": 8, "max_iter": 500, "min_samples_leaf": 20, "l2_regularization": 0.0, "max_leaf_nodes": 63},
        {"name": "cfg_b", "learning_rate": 0.02, "max_depth": 8, "max_iter": 800, "min_samples_leaf": 20, "l2_regularization": 0.0, "max_leaf_nodes": 63},
        {"name": "cfg_c", "learning_rate": 0.02, "max_depth": 10, "max_iter": 700, "min_samples_leaf": 15, "l2_regularization": 0.0, "max_leaf_nodes": 63},
        {"name": "cfg_d", "learning_rate": 0.03, "max_depth": 10, "max_iter": 600, "min_samples_leaf": 10, "l2_regularization": 0.05, "max_leaf_nodes": 127},
        {"name": "cfg_e", "learning_rate": 0.015, "max_depth": 10, "max_iter": 1000, "min_samples_leaf": 10, "l2_regularization": 0.0, "max_leaf_nodes": 127},
        {"name": "cfg_f", "learning_rate": 0.025, "max_depth": 12, "max_iter": 800, "min_samples_leaf": 10, "l2_regularization": 0.0, "max_leaf_nodes": 127},
    ]

    leaderboard = []
    best_bundle = None

    for cfg in configs:
        print(f"\nTraining {cfg['name']} ...")

        model = build_pipeline(cfg)
        model.fit(X_train, y_train, classifier__sample_weight=sample_weight)

        val_scores = model.predict_proba(X_val)[:, 1]
        val_pr_auc = average_precision_score(y_val, val_scores)
        val_roc_auc = roc_auc_score(y_val, val_scores)

        threshold, val_precision, val_recall, val_f1 = threshold_search(
            y_val, val_scores, precision_floor=0.80
        )

        row = {
            "config_name": cfg["name"],
            "learning_rate": cfg["learning_rate"],
            "max_depth": cfg["max_depth"],
            "max_iter": cfg["max_iter"],
            "min_samples_leaf": cfg["min_samples_leaf"],
            "l2_regularization": cfg["l2_regularization"],
            "max_leaf_nodes": cfg["max_leaf_nodes"],
            "threshold": threshold,
            "validation_precision": val_precision,
            "validation_recall": val_recall,
            "validation_f1": val_f1,
            "validation_pr_auc": val_pr_auc,
            "validation_roc_auc": val_roc_auc,
        }
        leaderboard.append(row)

        selection_key = (val_pr_auc, val_f1, val_precision)
        if best_bundle is None or selection_key > best_bundle["selection_key"]:
            best_bundle = {
                "config": cfg,
                "model": model,
                "threshold": threshold,
                "selection_key": selection_key,
            }

        print(
            f"  threshold={threshold:.2f} | "
            f"val_precision={val_precision:.6f} | "
            f"val_recall={val_recall:.6f} | "
            f"val_f1={val_f1:.6f} | "
            f"val_pr_auc={val_pr_auc:.6f} | "
            f"val_roc_auc={val_roc_auc:.6f}"
        )

    leaderboard_df = pd.DataFrame(leaderboard).sort_values(
        ["validation_pr_auc", "validation_f1", "validation_precision"],
        ascending=False
    ).reset_index(drop=True)

    best_model = best_bundle["model"]
    best_cfg = best_bundle["config"]
    best_threshold = best_bundle["threshold"]

    val_metrics = evaluate_split(val_df, best_model, feature_cols, "validation", best_threshold)
    test_metrics = evaluate_split(test_df, best_model, feature_cols, "test", best_threshold)

    metrics_df = pd.DataFrame([val_metrics, test_metrics])

    model_path = models_dir / "hgb_v2_max_candidate.joblib"
    config_path = models_dir / "hgb_v2_max_candidate_config.json"
    metrics_path = results_dir / "hgb_v2_max_metrics.csv"
    leaderboard_path = results_dir / "hgb_v2_max_leaderboard.csv"

    joblib.dump(best_model, model_path)
    metrics_df.to_csv(metrics_path, index=False)
    leaderboard_df.to_csv(leaderboard_path, index=False)

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_config": best_cfg,
                "selected_threshold": best_threshold,
                "feature_count": len(feature_cols),
                "dropped_all_nan_features": dropped_all_nan,
                "feature_cols": feature_cols,
            },
            f,
            indent=2,
        )

    print("\n✅ HGB v2 max refinement completed successfully.")
    print(f"Best config: {best_cfg['name']}")
    print(f"Best threshold: {best_threshold}")
    print(f"Saved model to: {model_path}")
    print(f"Saved config to: {config_path}")
    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved leaderboard to: {leaderboard_path}")

    print("\nLeaderboard:")
    print(leaderboard_df.to_string(index=False))

    print("\nFinal selected metrics:")
    print(metrics_df.to_string(index=False))

    print(f"\nNumber of features used: {len(feature_cols)}")
    if dropped_all_nan:
        print("Dropped all-NaN features:", dropped_all_nan)


if __name__ == "__main__":
    main()