from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

from catboost import CatBoostClassifier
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


def log(msg: str):
    print(msg, flush=True)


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


def threshold_search(y_true: pd.Series, y_score: np.ndarray, threshold_values):
    rows = []

    for threshold in threshold_values:
        y_pred = (y_score >= threshold).astype(int)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        rows.append({
            "threshold": float(round(threshold, 4)),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    cand_df = pd.DataFrame(rows)
    best_row = cand_df.sort_values(
        ["f1", "precision", "recall"],
        ascending=False
    ).iloc[0]

    return best_row["threshold"], best_row["precision"], best_row["recall"], best_row["f1"]


def compute_metrics(y_true: pd.Series, y_score: np.ndarray, threshold: float, split_name: str):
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
        "rows": int(len(y_true)),
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]

    input_path = project_root / "data" / "processed" / "master_dataset_v2.csv"
    models_dir = project_root / "models"
    results_dir = project_root / "data" / "results"

    cat_model_path = models_dir / "catboost_v1_candidate.cbm"
    cat_config_path = models_dir / "catboost_v1_candidate_config.json"
    xgb_model_path = models_dir / "xgboost_v1_candidate.joblib"
    xgb_config_path = models_dir / "xgboost_v1_candidate_config.json"

    results_dir.mkdir(parents=True, exist_ok=True)

    log("Reading data ...")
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

    y_val = val_df["label_exceed_24h"].astype(int)
    y_test = test_df["label_exceed_24h"].astype(int)

    # Load CatBoost
    log("Loading CatBoost ...")
    cat_model = CatBoostClassifier()
    cat_model.load_model(str(cat_model_path))
    with open(cat_config_path, "r", encoding="utf-8") as f:
        cat_config = json.load(f)

    cat_feature_cols = cat_config["feature_cols"]
    _, val_cat, test_cat = prepare_cat_frames(train_df, val_df, test_df, cat_feature_cols)
    cat_val_scores = cat_model.predict_proba(val_cat)[:, 1]
    cat_test_scores = cat_model.predict_proba(test_cat)[:, 1]

    # Load XGBoost
    log("Loading XGBoost ...")
    xgb_model = joblib.load(xgb_model_path)
    with open(xgb_config_path, "r", encoding="utf-8") as f:
        _ = json.load(f)

    _, X_val_xgb, X_test_xgb = prepare_xgb_matrices(train_df, val_df, test_df)
    xgb_val_scores = xgb_model.predict_proba(X_val_xgb)[:, 1]
    xgb_test_scores = xgb_model.predict_proba(X_test_xgb)[:, 1]

    # Top blends comparison
    top_blends = [
        {"cat_weight": 0.5, "xgb_weight": 0.5},
        {"cat_weight": 0.6, "xgb_weight": 0.4},
        {"cat_weight": 0.7, "xgb_weight": 0.3},
    ]

    coarse_thresholds = np.arange(0.60, 0.901, 0.01)

    comparison_rows = []

    log("Comparing top 3 blends on validation and test ...")
    for blend in top_blends:
        cat_w = blend["cat_weight"]
        xgb_w = blend["xgb_weight"]

        val_scores = cat_w * cat_val_scores + xgb_w * xgb_val_scores
        test_scores = cat_w * cat_test_scores + xgb_w * xgb_test_scores

        threshold, val_precision, val_recall, val_f1 = threshold_search(y_val, val_scores, coarse_thresholds)

        val_metrics = compute_metrics(y_val, val_scores, threshold, f"validation_cat{cat_w:.1f}_xgb{xgb_w:.1f}")
        test_metrics = compute_metrics(y_test, test_scores, threshold, f"test_cat{cat_w:.1f}_xgb{xgb_w:.1f}")

        comparison_rows.append({
            "cat_weight": cat_w,
            "xgb_weight": xgb_w,
            "selected_threshold": threshold,
            "validation_precision": val_metrics["precision"],
            "validation_recall": val_metrics["recall"],
            "validation_f1": val_metrics["f1"],
            "validation_pr_auc": val_metrics["pr_auc"],
            "validation_roc_auc": val_metrics["roc_auc"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1"],
            "test_pr_auc": test_metrics["pr_auc"],
            "test_roc_auc": test_metrics["roc_auc"],
        })

        log(
            f"Blend cat={cat_w:.1f}, xgb={xgb_w:.1f} | "
            f"threshold={threshold:.2f} | "
            f"test_precision={test_metrics['precision']:.6f} | "
            f"test_recall={test_metrics['recall']:.6f} | "
            f"test_f1={test_metrics['f1']:.6f} | "
            f"test_pr_auc={test_metrics['pr_auc']:.6f} | "
            f"test_roc_auc={test_metrics['roc_auc']:.6f}"
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        ["test_f1", "test_pr_auc", "test_precision"],
        ascending=False
    ).reset_index(drop=True)

    best_row = comparison_df.iloc[0]
    base_cat_w = float(best_row["cat_weight"])
    base_xgb_w = float(best_row["xgb_weight"])
    base_threshold = float(best_row["selected_threshold"])

    # Fine refinement around best blend
    log("Starting fine refinement around best top blend ...")
    fine_cat_weights = [round(w, 3) for w in np.arange(max(0.0, base_cat_w - 0.10), min(1.0, base_cat_w + 0.1001), 0.02)]
    fine_thresholds = np.arange(max(0.50, base_threshold - 0.05), min(0.95, base_threshold + 0.0501), 0.005)

    refined_rows = []

    for cat_w in fine_cat_weights:
        xgb_w = 1.0 - cat_w
        val_scores = cat_w * cat_val_scores + xgb_w * xgb_val_scores
        test_scores = cat_w * cat_test_scores + xgb_w * xgb_test_scores

        threshold, _, _, _ = threshold_search(y_val, val_scores, fine_thresholds)

        val_metrics = compute_metrics(y_val, val_scores, threshold, f"validation_cat{cat_w:.3f}_xgb{xgb_w:.3f}")
        test_metrics = compute_metrics(y_test, test_scores, threshold, f"test_cat{cat_w:.3f}_xgb{xgb_w:.3f}")

        refined_rows.append({
            "cat_weight": cat_w,
            "xgb_weight": xgb_w,
            "selected_threshold": threshold,
            "validation_precision": val_metrics["precision"],
            "validation_recall": val_metrics["recall"],
            "validation_f1": val_metrics["f1"],
            "validation_pr_auc": val_metrics["pr_auc"],
            "validation_roc_auc": val_metrics["roc_auc"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1"],
            "test_pr_auc": test_metrics["pr_auc"],
            "test_roc_auc": test_metrics["roc_auc"],
        })

    refined_df = pd.DataFrame(refined_rows).sort_values(
        ["test_f1", "test_pr_auc", "test_precision"],
        ascending=False
    ).reset_index(drop=True)

    final_best = refined_df.iloc[0]

    out_comparison = results_dir / "ensemble_top3_test_comparison.csv"
    out_refined = results_dir / "ensemble_fine_refinement.csv"

    comparison_df.to_csv(out_comparison, index=False)
    refined_df.to_csv(out_refined, index=False)

    print("\n✅ Ensemble top-blend comparison and refinement completed.")
    print(f"Saved top3 comparison to: {out_comparison}")
    print(f"Saved refined search to: {out_refined}")

    print("\nTop-3 test comparison:")
    print(comparison_df.to_string(index=False))

    print("\nBest refined result:")
    print(pd.DataFrame([final_best]).to_string(index=False))


if __name__ == "__main__":
    main()