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


def find_best_f1_threshold(y_true: pd.Series, y_score: np.ndarray):
    best_threshold = 0.5
    best_f1 = -1.0
    best_precision = -1.0
    best_recall = -1.0

    for threshold in np.arange(0.30, 0.951, 0.01):
        y_pred = (y_score >= threshold).astype(int)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        if (
            (f1 > best_f1)
            or (f1 == best_f1 and precision > best_precision)
            or (f1 == best_f1 and precision == best_precision and recall > best_recall)
        ):
            best_threshold = float(round(threshold, 2))
            best_f1 = f1
            best_precision = precision
            best_recall = recall

    return best_threshold, best_f1


def find_warning_threshold(y_true: pd.Series, y_score: np.ndarray, precision_floor: float = 0.80):
    chosen = None

    for threshold in np.arange(0.30, 0.951, 0.01):
        y_pred = (y_score >= threshold).astype(int)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        if precision >= precision_floor:
            candidate = {
                "threshold": float(round(threshold, 2)),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
            if chosen is None or candidate["recall"] > chosen["recall"]:
                chosen = candidate

    return chosen


def evaluate_split(df: pd.DataFrame, model: Pipeline, feature_cols: list[str], split_name: str, threshold: float):
    X = df[feature_cols]
    y_true = df["label_exceed_24h"].astype(int)

    y_score = model.predict_proba(X)[:, 1]
    y_pred = (y_score >= threshold).astype(int)

    metrics = {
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

    preds = df[["site_id", "timestamp", "label_exceed_24h"]].copy()
    preds["prediction"] = y_pred
    preds["score"] = y_score
    return metrics, preds


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    input_path = project_root / "data" / "processed" / "master_dataset_v3.csv"
    results_dir = project_root / "data" / "results"
    models_dir = project_root / "models"

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    # convert likely numeric columns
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

    X_train = train_df[feature_cols]
    y_train = train_df["label_exceed_24h"].astype(int)
    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", HistGradientBoostingClassifier(
                learning_rate=0.03,
                max_depth=8,
                max_iter=600,
                min_samples_leaf=20,
                l2_regularization=0.0,
                max_leaf_nodes=63,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=20,
                random_state=42,
            )),
        ]
    )

    model.fit(X_train, y_train, classifier__sample_weight=sample_weight)

    val_scores = model.predict_proba(val_df[feature_cols])[:, 1]

    best_f1_threshold, best_val_f1 = find_best_f1_threshold(
        val_df["label_exceed_24h"].astype(int), val_scores
    )

    warning_choice = find_warning_threshold(
        val_df["label_exceed_24h"].astype(int),
        val_scores,
        precision_floor=0.80,
    )

    # Evaluate best-F1 mode
    f1_val_metrics, f1_val_preds = evaluate_split(val_df, model, feature_cols, "validation", best_f1_threshold)
    f1_test_metrics, f1_test_preds = evaluate_split(test_df, model, feature_cols, "test", best_f1_threshold)

    # Evaluate warning mode if available
    warning_metrics_df = pd.DataFrame()
    if warning_choice is not None:
        warning_threshold = warning_choice["threshold"]
        warn_val_metrics, warn_val_preds = evaluate_split(val_df, model, feature_cols, "validation_warning", warning_threshold)
        warn_test_metrics, warn_test_preds = evaluate_split(test_df, model, feature_cols, "test_warning", warning_threshold)
        warning_metrics_df = pd.DataFrame([warn_val_metrics, warn_test_metrics])
    else:
        warning_threshold = None
        warn_val_preds = pd.DataFrame()
        warn_test_preds = pd.DataFrame()

    metrics_df = pd.DataFrame([f1_val_metrics, f1_test_metrics])

    model_path = models_dir / "hgb_v3_candidate.joblib"
    config_path = models_dir / "hgb_v3_candidate_config.json"
    metrics_path = results_dir / "hgb_v3_metrics.csv"
    warning_metrics_path = results_dir / "hgb_v3_warning_metrics.csv"
    f1_val_preds_path = results_dir / "hgb_v3_validation_predictions.csv"
    f1_test_preds_path = results_dir / "hgb_v3_test_predictions.csv"
    warn_val_preds_path = results_dir / "hgb_v3_validation_warning_predictions.csv"
    warn_test_preds_path = results_dir / "hgb_v3_test_warning_predictions.csv"

    joblib.dump(model, model_path)
    metrics_df.to_csv(metrics_path, index=False)
    warning_metrics_df.to_csv(warning_metrics_path, index=False)
    f1_val_preds.to_csv(f1_val_preds_path, index=False)
    f1_test_preds.to_csv(f1_test_preds_path, index=False)
    if not warn_val_preds.empty:
        warn_val_preds.to_csv(warn_val_preds_path, index=False)
        warn_test_preds.to_csv(warn_test_preds_path, index=False)

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_f1_threshold": best_f1_threshold,
                "best_validation_f1": best_val_f1,
                "warning_threshold": warning_threshold,
                "precision_floor_for_warning": 0.80,
                "feature_count": len(feature_cols),
                "feature_cols": feature_cols,
            },
            f,
            indent=2,
        )

    print("✅ HGB v3 trained successfully.")
    print(f"Saved model to: {model_path}")
    print(f"Saved config to: {config_path}")
    print(f"Saved F1-mode metrics to: {metrics_path}")
    print(f"Saved warning-mode metrics to: {warning_metrics_path}")
    print(f"\nBest F1 threshold: {best_f1_threshold}")
    print(f"Best validation F1 during tuning: {best_val_f1:.6f}")
    print(f"Warning threshold: {warning_threshold}")

    print("\nF1-mode metrics:")
    print(metrics_df.to_string(index=False))

    if not warning_metrics_df.empty:
        print("\nWarning-mode metrics:")
        print(warning_metrics_df.to_string(index=False))

    print(f"\nNumber of features used: {len(feature_cols)}")


if __name__ == "__main__":
    main()