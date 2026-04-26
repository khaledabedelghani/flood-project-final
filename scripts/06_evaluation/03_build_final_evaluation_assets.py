from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from catboost import CatBoostClassifier
from sklearn.metrics import confusion_matrix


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


def add_risk_bucket(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    bins = [-np.inf, 0.20, 0.50, 0.80, np.inf]
    labels = ["low", "moderate", "high", "critical"]
    df["risk_bucket"] = pd.cut(df["ensemble_score"], bins=bins, labels=labels)
    return df


def main():
    project_root = Path(__file__).resolve().parents[2]

    input_path = project_root / "data" / "processed" / "master_dataset_v2.csv"
    models_dir = project_root / "models"
    results_dir = project_root / "data" / "results"

    eval_dir = project_root / "data" / "results" / "final_evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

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

    # load final config
    with open(models_dir / "final_model_config.json", "r", encoding="utf-8") as f:
        final_cfg = json.load(f)

    cat_weight = final_cfg["ensemble_weights"]["catboost_weight"]
    xgb_weight = final_cfg["ensemble_weights"]["xgboost_weight"]
    threshold = final_cfg["decision_threshold"]

    # load models
    cat_model = CatBoostClassifier()
    cat_model.load_model(str(models_dir / final_cfg["base_models"]["catboost_model_file"]))
    xgb_model = joblib.load(models_dir / final_cfg["base_models"]["xgboost_model_file"])

    with open(models_dir / final_cfg["base_models"]["catboost_config_file"], "r", encoding="utf-8") as f:
        cat_cfg = json.load(f)

    cat_feature_cols = cat_cfg["feature_cols"]

    _, _, test_cat = prepare_cat_frames(train_df, val_df, test_df, cat_feature_cols)
    _, _, X_test_xgb = prepare_xgb_matrices(train_df, val_df, test_df)

    cat_scores = cat_model.predict_proba(test_cat)[:, 1]
    xgb_scores = xgb_model.predict_proba(X_test_xgb)[:, 1]
    ensemble_scores = cat_weight * cat_scores + xgb_weight * xgb_scores
    y_true = test_df["label_exceed_24h"].astype(int).to_numpy()
    y_pred = (ensemble_scores >= threshold).astype(int)

    out = test_df[["site_id", "timestamp", "site_name", "river_name", "state", "region", "label_exceed_24h"]].copy()
    out["cat_score"] = cat_scores
    out["xgb_score"] = xgb_scores
    out["ensemble_score"] = ensemble_scores
    out["prediction"] = y_pred
    out = add_risk_bucket(out)

    # confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    cm_df = pd.DataFrame([{
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }])

    # per-site evaluation
    site_rows = []
    for site_id, g in out.groupby("site_id"):
        yt = g["label_exceed_24h"].astype(int).to_numpy()
        yp = g["prediction"].astype(int).to_numpy()

        tp_s = int(((yt == 1) & (yp == 1)).sum())
        fp_s = int(((yt == 0) & (yp == 1)).sum())
        fn_s = int(((yt == 1) & (yp == 0)).sum())

        precision = tp_s / max(tp_s + fp_s, 1)
        recall = tp_s / max(tp_s + fn_s, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)

        site_rows.append({
            "site_id": site_id,
            "site_name": g["site_name"].iloc[0],
            "state": g["state"].iloc[0],
            "rows": len(g),
            "positives": int((yt == 1).sum()),
            "predicted_positives": int((yp == 1).sum()),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "avg_ensemble_score": float(g["ensemble_score"].mean()),
        })

    site_df = pd.DataFrame(site_rows).sort_values(["f1", "precision", "recall"], ascending=False)

    # risk bucket summary
    risk_df = (
        out.groupby("risk_bucket", dropna=False)
        .agg(
            rows=("risk_bucket", "size"),
            positives=("label_exceed_24h", "sum"),
            predicted_positives=("prediction", "sum"),
            avg_score=("ensemble_score", "mean"),
        )
        .reset_index()
    )

    # score distribution summary
    score_summary_df = pd.DataFrame([{
        "score_min": float(out["ensemble_score"].min()),
        "score_p25": float(out["ensemble_score"].quantile(0.25)),
        "score_p50": float(out["ensemble_score"].quantile(0.50)),
        "score_p75": float(out["ensemble_score"].quantile(0.75)),
        "score_p90": float(out["ensemble_score"].quantile(0.90)),
        "score_p95": float(out["ensemble_score"].quantile(0.95)),
        "score_max": float(out["ensemble_score"].max()),
        "threshold": float(threshold),
    }])

    # comparison table
    comparison_rows = [
        {
            "model_name": "catboost_v1",
            "test_precision": 0.970522,
            "test_recall": 0.593209,
            "test_f1": 0.736344,
            "test_pr_auc": 0.739355,
            "test_roc_auc": 0.944651,
        },
        {
            "model_name": "xgboost_v1",
            "test_precision": 0.955605,
            "test_recall": 0.600931,
            "test_f1": 0.737859,
            "test_pr_auc": 0.733549,
            "test_roc_auc": 0.933467,
        },
        {
            "model_name": "refined_tabular_ensemble_final",
            "test_precision": 0.920716,
            "test_recall": 0.626572,
            "test_f1": 0.745685,
            "test_pr_auc": 0.743295,
            "test_roc_auc": 0.943938,
        },
    ]
    comparison_df = pd.DataFrame(comparison_rows).sort_values(["test_f1", "test_pr_auc"], ascending=False)

    # save
    out.to_csv(eval_dir / "final_test_predictions_with_scores.csv", index=False)
    cm_df.to_csv(eval_dir / "confusion_matrix_summary.csv", index=False)
    site_df.to_csv(eval_dir / "per_site_evaluation.csv", index=False)
    risk_df.to_csv(eval_dir / "risk_bucket_summary.csv", index=False)
    score_summary_df.to_csv(eval_dir / "score_distribution_summary.csv", index=False)
    comparison_df.to_csv(eval_dir / "final_model_comparison_table.csv", index=False)

    print("✅ Final evaluation assets built successfully.")
    print(f"Saved evaluation directory: {eval_dir}")
    print("\nConfusion matrix summary:")
    print(cm_df.to_string(index=False))
    print("\nTop sites by F1:")
    print(site_df.head(10).to_string(index=False))
    print("\nRisk bucket summary:")
    print(risk_df.to_string(index=False))
    print("\nFinal comparison table:")
    print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()