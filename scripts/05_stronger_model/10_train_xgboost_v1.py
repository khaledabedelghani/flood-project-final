from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

from xgboost import XGBClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
)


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


def threshold_search(y_true: pd.Series, y_score: np.ndarray, precision_floor: float = 0.80):
    rows = []

    for threshold in np.arange(0.30, 0.951, 0.01):
        y_pred = (y_score >= threshold).astype(int)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        rows.append({
            "threshold": float(round(threshold, 2)),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    cand_df = pd.DataFrame(rows)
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


def evaluate_split(df_meta: pd.DataFrame, X: pd.DataFrame, y_true: pd.Series, model, split_name: str, threshold: float):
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
        "rows": int(len(y_true)),
    }

    preds = df_meta[["site_id", "timestamp", "label_exceed_24h"]].copy()
    preds["prediction"] = y_pred
    preds["score"] = y_score

    return metrics, preds


def prepare_xgb_matrices(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
    excluded = {
        "site_name", "river_name",
        "weather_station_id", "weather_station_name",
        "timestamp", "weather_ref_date",
        "future_max_stage_24h", "label_exceed_24h",
        "notes", "nwps_id", "data_split"
    }

    feature_cols = [c for c in train_df.columns if c not in excluded]

    # Use categorical cols that matter
    categorical_cols = [c for c in ["site_id", "region", "weather_quality_label", "state"] if c in feature_cols]

    # Separate meta info
    train_meta = train_df[["site_id", "timestamp", "label_exceed_24h"]].copy()
    val_meta = val_df[["site_id", "timestamp", "label_exceed_24h"]].copy()
    test_meta = test_df[["site_id", "timestamp", "label_exceed_24h"]].copy()

    # Build raw feature frames
    X_train_raw = train_df[feature_cols].copy()
    X_val_raw = val_df[feature_cols].copy()
    X_test_raw = test_df[feature_cols].copy()

    # Cast categoricals to string cleanly
    for col in categorical_cols:
        X_train_raw[col] = X_train_raw[col].astype(str).fillna("missing")
        X_val_raw[col] = X_val_raw[col].astype(str).fillna("missing")
        X_test_raw[col] = X_test_raw[col].astype(str).fillna("missing")

    # One-hot encode based on train columns, then align val/test
    X_train = pd.get_dummies(X_train_raw, columns=categorical_cols, dummy_na=False)
    X_val = pd.get_dummies(X_val_raw, columns=categorical_cols, dummy_na=False)
    X_test = pd.get_dummies(X_test_raw, columns=categorical_cols, dummy_na=False)

    X_val = X_val.reindex(columns=X_train.columns, fill_value=0)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    # Keep only columns that are not بالكامل NaN في train
    keep_cols = [c for c in X_train.columns if X_train[c].notna().sum() > 0]
    dropped_all_nan = [c for c in X_train.columns if c not in keep_cols]

    X_train = X_train[keep_cols].copy()
    X_val = X_val[keep_cols].copy()
    X_test = X_test[keep_cols].copy()

    # Convert to numeric and clean inf
    for frame in [X_train, X_val, X_test]:
        for col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame.replace([np.inf, -np.inf], np.nan, inplace=True)

    y_train = train_df["label_exceed_24h"].astype(int)
    y_val = val_df["label_exceed_24h"].astype(int)
    y_test = test_df["label_exceed_24h"].astype(int)

    return (
        train_meta, val_meta, test_meta,
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        keep_cols, dropped_all_nan, categorical_cols
    )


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

    # Keep categorical columns as strings
    for col in ["site_id", "region", "weather_quality_label", "state"]:
        if col in df.columns:
            df[col] = df[col].astype(str).fillna("missing")

    # Convert likely numeric columns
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

    (
        train_meta, val_meta, test_meta,
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        feature_cols, dropped_all_nan, categorical_cols
    ) = prepare_xgb_matrices(train_df, val_df, test_df)

    # class imbalance handling
    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())
    scale_pos_weight = negative_count / max(positive_count, 1)

    candidate_configs = [
        {
            "name": "xgb_cfg_a",
            "max_depth": 8,
            "learning_rate": 0.03,
            "n_estimators": 1500,
            "min_child_weight": 5,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_lambda": 2.0,
            "reg_alpha": 0.0,
            "gamma": 0.0,
        },
        {
            "name": "xgb_cfg_b",
            "max_depth": 10,
            "learning_rate": 0.03,
            "n_estimators": 1800,
            "min_child_weight": 3,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_lambda": 2.0,
            "reg_alpha": 0.0,
            "gamma": 0.0,
        },
        {
            "name": "xgb_cfg_c",
            "max_depth": 10,
            "learning_rate": 0.02,
            "n_estimators": 2200,
            "min_child_weight": 2,
            "subsample": 0.90,
            "colsample_bytree": 0.90,
            "reg_lambda": 1.5,
            "reg_alpha": 0.0,
            "gamma": 0.0,
        },
    ]

    leaderboard = []
    best_bundle = None

    for cfg in candidate_configs:
        print(f"\nTraining {cfg['name']} ...")

        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            n_estimators=cfg["n_estimators"],
            min_child_weight=cfg["min_child_weight"],
            subsample=cfg["subsample"],
            colsample_bytree=cfg["colsample_bytree"],
            reg_lambda=cfg["reg_lambda"],
            reg_alpha=cfg["reg_alpha"],
            gamma=cfg["gamma"],
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=-1,
            early_stopping_rounds=100,
        )

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        val_scores = model.predict_proba(X_val)[:, 1]
        val_pr_auc = average_precision_score(y_val, val_scores)
        val_roc_auc = roc_auc_score(y_val, val_scores)

        threshold, val_precision, val_recall, val_f1 = threshold_search(
            y_val, val_scores, precision_floor=0.80
        )

        row = {
            "config_name": cfg["name"],
            "max_depth": cfg["max_depth"],
            "learning_rate": cfg["learning_rate"],
            "n_estimators": cfg["n_estimators"],
            "min_child_weight": cfg["min_child_weight"],
            "subsample": cfg["subsample"],
            "colsample_bytree": cfg["colsample_bytree"],
            "reg_lambda": cfg["reg_lambda"],
            "threshold": threshold,
            "validation_precision": val_precision,
            "validation_recall": val_recall,
            "validation_f1": val_f1,
            "validation_pr_auc": val_pr_auc,
            "validation_roc_auc": val_roc_auc,
            "best_iteration": int(model.best_iteration) if model.best_iteration is not None else None,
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

    val_metrics, val_preds = evaluate_split(val_meta, X_val, y_val, best_model, "validation", best_threshold)
    test_metrics, test_preds = evaluate_split(test_meta, X_test, y_test, best_model, "test", best_threshold)

    metrics_df = pd.DataFrame([val_metrics, test_metrics])

    model_path = models_dir / "xgboost_v1_candidate.joblib"
    config_path = models_dir / "xgboost_v1_candidate_config.json"
    metrics_path = results_dir / "xgboost_v1_metrics.csv"
    leaderboard_path = results_dir / "xgboost_v1_leaderboard.csv"
    val_preds_path = results_dir / "xgboost_v1_validation_predictions.csv"
    test_preds_path = results_dir / "xgboost_v1_test_predictions.csv"

    joblib.dump(best_model, model_path)
    metrics_df.to_csv(metrics_path, index=False)
    leaderboard_df.to_csv(leaderboard_path, index=False)
    val_preds.to_csv(val_preds_path, index=False)
    test_preds.to_csv(test_preds_path, index=False)

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_config": best_cfg,
                "selected_threshold": best_threshold,
                "scale_pos_weight": scale_pos_weight,
                "feature_count": len(feature_cols),
                "categorical_features_original": categorical_cols,
                "dropped_all_nan_features": dropped_all_nan,
                "feature_cols_after_encoding": feature_cols,
            },
            f,
            indent=2,
        )

    print("\n✅ XGBoost v1 trained successfully.")
    print(f"Best config: {best_cfg['name']}")
    print(f"Best threshold: {best_threshold}")
    print(f"Saved model to: {model_path}")
    print(f"Saved config to: {config_path}")
    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved leaderboard to: {leaderboard_path}")
    print(f"Saved validation predictions to: {val_preds_path}")
    print(f"Saved test predictions to: {test_preds_path}")

    print("\nLeaderboard:")
    print(leaderboard_df.to_string(index=False))

    print("\nFinal selected metrics:")
    print(metrics_df.to_string(index=False))

    print(f"\nNumber of encoded features used: {len(feature_cols)}")
    print("Original categorical features used:", categorical_cols)
    if dropped_all_nan:
        print("Dropped all-NaN features:", dropped_all_nan)


if __name__ == "__main__":
    main()