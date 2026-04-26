from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import time

from catboost import CatBoostClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
)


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


def evaluate_scores(df_meta: pd.DataFrame, y_true: pd.Series, y_score: np.ndarray, split_name: str, threshold: float):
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
    categorical_cols = [c for c in ["site_id", "region", "weather_quality_label", "state"] if c in feature_cols]

    X_train_raw = train_df[feature_cols].copy()
    X_val_raw = val_df[feature_cols].copy()
    X_test_raw = test_df[feature_cols].copy()

    for col in categorical_cols:
        X_train_raw[col] = X_train_raw[col].astype(str).fillna("missing")
        X_val_raw[col] = X_val_raw[col].astype(str).fillna("missing")
        X_test_raw[col] = X_test_raw[col].astype(str).fillna("missing")

    log("Starting get_dummies for XGBoost matrices...")
    X_train = pd.get_dummies(X_train_raw, columns=categorical_cols, dummy_na=False)
    log(f"Train encoded shape: {X_train.shape}")
    X_val = pd.get_dummies(X_val_raw, columns=categorical_cols, dummy_na=False)
    log(f"Validation encoded shape before align: {X_val.shape}")
    X_test = pd.get_dummies(X_test_raw, columns=categorical_cols, dummy_na=False)
    log(f"Test encoded shape before align: {X_test.shape}")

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

    return X_train, X_val, X_test, keep_cols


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


def main() -> None:
    t0 = time.time()

    project_root = Path(__file__).resolve().parents[2]

    input_path = project_root / "data" / "processed" / "master_dataset_v2.csv"
    models_dir = project_root / "models"
    results_dir = project_root / "data" / "results"

    cat_model_path = models_dir / "catboost_v1_candidate.cbm"
    cat_config_path = models_dir / "catboost_v1_candidate_config.json"
    xgb_model_path = models_dir / "xgboost_v1_candidate.joblib"
    xgb_config_path = models_dir / "xgboost_v1_candidate_config.json"

    results_dir.mkdir(parents=True, exist_ok=True)

    log("Reading master_dataset_v2.csv ...")
    df = pd.read_csv(input_path, dtype={"site_id": str})
    log(f"Raw rows loaded: {len(df)}")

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
    log("Converting numeric columns ...")
    for col in df.columns:
        if col not in skip_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)

    log("Filtering valid rows ...")
    df = filter_valid_rows(df)
    log(f"Rows after filtering: {len(df)}")

    log("Creating time splits ...")
    train_df, val_df, test_df = create_time_splits(df)
    log(f"Train rows: {len(train_df)} | Val rows: {len(val_df)} | Test rows: {len(test_df)}")

    y_val = val_df["label_exceed_24h"].astype(int)
    y_test = test_df["label_exceed_24h"].astype(int)

    val_meta = val_df[["site_id", "timestamp", "label_exceed_24h"]].copy()
    test_meta = test_df[["site_id", "timestamp", "label_exceed_24h"]].copy()

    log("Loading CatBoost model/config ...")
    cat_model = CatBoostClassifier()
    cat_model.load_model(str(cat_model_path))
    with open(cat_config_path, "r", encoding="utf-8") as f:
        cat_config = json.load(f)
    cat_feature_cols = cat_config["feature_cols"]
    log(f"CatBoost feature count: {len(cat_feature_cols)}")

    log("Preparing CatBoost frames ...")
    _, val_cat, test_cat = prepare_cat_frames(train_df, val_df, test_df, cat_feature_cols)

    log("Scoring CatBoost validation/test ...")
    cat_val_scores = cat_model.predict_proba(val_cat)[:, 1]
    cat_test_scores = cat_model.predict_proba(test_cat)[:, 1]

    log("Loading XGBoost model/config ...")
    xgb_model = joblib.load(xgb_model_path)
    with open(xgb_config_path, "r", encoding="utf-8") as f:
        xgb_config = json.load(f)

    log("Preparing XGBoost matrices ...")
    _, X_val_xgb, X_test_xgb, xgb_feature_cols = prepare_xgb_matrices(train_df, val_df, test_df)
    log(f"XGBoost encoded feature count: {len(xgb_feature_cols)}")

    log("Scoring XGBoost validation/test ...")
    xgb_val_scores = xgb_model.predict_proba(X_val_xgb)[:, 1]
    xgb_test_scores = xgb_model.predict_proba(X_test_xgb)[:, 1]

    blend_weights = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    leaderboard = []
    best_bundle = None

    log("Starting blend search ...")
    for cat_w in blend_weights:
        xgb_w = 1.0 - cat_w
        blend_val_scores = cat_w * cat_val_scores + xgb_w * xgb_val_scores

        threshold, val_precision, val_recall, val_f1 = threshold_search(
            y_val, blend_val_scores, precision_floor=0.80
        )
        val_pr_auc = average_precision_score(y_val, blend_val_scores)
        val_roc_auc = roc_auc_score(y_val, blend_val_scores)

        row = {
            "cat_weight": cat_w,
            "xgb_weight": xgb_w,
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
                "cat_weight": cat_w,
                "xgb_weight": xgb_w,
                "threshold": threshold,
                "selection_key": selection_key,
            }

        log(
            f"Blend cat={cat_w:.1f}, xgb={xgb_w:.1f} | "
            f"threshold={threshold:.2f} | "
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

    best_cat_w = best_bundle["cat_weight"]
    best_xgb_w = best_bundle["xgb_weight"]
    best_threshold = best_bundle["threshold"]

    best_val_scores = best_cat_w * cat_val_scores + best_xgb_w * xgb_val_scores
    best_test_scores = best_cat_w * cat_test_scores + best_xgb_w * xgb_test_scores

    val_metrics, val_preds = evaluate_scores(val_meta, y_val, best_val_scores, "validation", best_threshold)
    test_metrics, test_preds = evaluate_scores(test_meta, y_test, best_test_scores, "test", best_threshold)

    metrics_df = pd.DataFrame([val_metrics, test_metrics])

    config_path = models_dir / "cat_xgb_ensemble_v1_config.json"
    metrics_path = results_dir / "cat_xgb_ensemble_v1_metrics.csv"
    leaderboard_path = results_dir / "cat_xgb_ensemble_v1_leaderboard.csv"
    val_preds_path = results_dir / "cat_xgb_ensemble_v1_validation_predictions.csv"
    test_preds_path = results_dir / "cat_xgb_ensemble_v1_test_predictions.csv"

    metrics_df.to_csv(metrics_path, index=False)
    leaderboard_df.to_csv(leaderboard_path, index=False)
    val_preds.to_csv(val_preds_path, index=False)
    test_preds.to_csv(test_preds_path, index=False)

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "cat_weight": best_cat_w,
                "xgb_weight": best_xgb_w,
                "selected_threshold": best_threshold,
            },
            f,
            indent=2,
        )

    log("\n✅ CatBoost + XGBoost ensemble evaluated successfully.")
    log(f"Best cat weight: {best_cat_w}")
    log(f"Best xgb weight: {best_xgb_w}")
    log(f"Best threshold: {best_threshold}")
    log(f"Saved config to: {config_path}")
    log(f"Saved metrics to: {metrics_path}")
    log(f"Saved leaderboard to: {leaderboard_path}")
    log(f"Saved validation predictions to: {val_preds_path}")
    log(f"Saved test predictions to: {test_preds_path}")
    log("\nLeaderboard:")
    log(leaderboard_df.to_string(index=False))
    log("\nFinal selected metrics:")
    log(metrics_df.to_string(index=False))
    log(f"\nTotal runtime: {time.time() - t0:.1f} seconds")


if __name__ == "__main__":
    main()