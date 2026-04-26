from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from catboost import CatBoostClassifier


def normalize_site_id(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(".0", "", regex=False)
        .str.zfill(8)
    )


def prepare_cat_frames(reference_df: pd.DataFrame, pred_df: pd.DataFrame, cat_feature_cols: list[str]):
    # ensure all expected catboost columns exist
    for col in cat_feature_cols:
        if col not in reference_df.columns:
            reference_df[col] = np.nan
        if col not in pred_df.columns:
            pred_df[col] = np.nan

    ref_cat = reference_df[cat_feature_cols].copy()
    pred_cat = pred_df[cat_feature_cols].copy()

    for col in ["site_id", "region", "weather_quality_label", "state"]:
        if col in ref_cat.columns:
            ref_cat[col] = ref_cat[col].astype(str).fillna("missing")
            pred_cat[col] = pred_cat[col].astype(str).fillna("missing")

    # all other catboost features should be numeric
    for col in ref_cat.columns:
        if col not in ["site_id", "region", "weather_quality_label", "state"]:
            ref_cat[col] = pd.to_numeric(ref_cat[col], errors="coerce")
            pred_cat[col] = pd.to_numeric(pred_cat[col], errors="coerce")

    ref_cat.replace([np.inf, -np.inf], np.nan, inplace=True)
    pred_cat.replace([np.inf, -np.inf], np.nan, inplace=True)

    return ref_cat, pred_cat


def prepare_xgb_matrices(reference_df: pd.DataFrame, pred_df: pd.DataFrame):
    excluded = {
        "site_name", "river_name",
        "weather_station_id", "weather_station_name",
        "timestamp", "weather_ref_date",
        "future_max_stage_24h", "label_exceed_24h",
        "notes", "nwps_id", "data_split"
    }

    feature_cols = [c for c in reference_df.columns if c not in excluded]
    categorical_cols = [c for c in ["site_id", "region", "weather_quality_label", "state"] if c in feature_cols]

    # make sure pred has every feature column seen in reference
    for col in feature_cols:
        if col not in pred_df.columns:
            pred_df[col] = np.nan

    X_ref_raw = reference_df[feature_cols].copy()
    X_pred_raw = pred_df[feature_cols].copy()

    for col in categorical_cols:
        X_ref_raw[col] = X_ref_raw[col].astype(str).fillna("missing")
        X_pred_raw[col] = X_pred_raw[col].astype(str).fillna("missing")

    X_ref = pd.get_dummies(X_ref_raw, columns=categorical_cols, dummy_na=False)
    X_pred = pd.get_dummies(X_pred_raw, columns=categorical_cols, dummy_na=False)

    X_pred = X_pred.reindex(columns=X_ref.columns, fill_value=0)

    keep_cols = [c for c in X_ref.columns if X_ref[c].notna().sum() > 0]
    X_pred = X_pred[keep_cols].copy()

    for col in X_pred.columns:
        X_pred[col] = pd.to_numeric(X_pred[col], errors="coerce")
    X_pred.replace([np.inf, -np.inf], np.nan, inplace=True)

    return X_pred


def add_risk_bucket(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    bins = [-np.inf, 0.20, 0.50, 0.80, np.inf]
    labels = ["low", "moderate", "high", "critical"]
    df["risk_bucket"] = pd.cut(df["ensemble_score"], bins=bins, labels=labels)
    return df


def main():
    project_root = Path(__file__).resolve().parents[2]

    # IMPORTANT:
    # final model was selected from the v2 feature universe,
    # so deployment input must follow the same schema.
    input_path = project_root / "data" / "processed" / "master_dataset_v2.csv"
    reference_path = project_root / "data" / "processed" / "master_dataset_v2.csv"

    models_dir = project_root / "models"
    output_dir = project_root / "data" / "results" / "deployment_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "final_ensemble_predictions.csv"

    with open(models_dir / "final_model_config.json", "r", encoding="utf-8") as f:
        final_cfg = json.load(f)

    cat_weight = final_cfg["ensemble_weights"]["catboost_weight"]
    xgb_weight = final_cfg["ensemble_weights"]["xgboost_weight"]
    threshold = final_cfg["decision_threshold"]

    cat_model = CatBoostClassifier()
    cat_model.load_model(str(models_dir / final_cfg["base_models"]["catboost_model_file"]))
    xgb_model = joblib.load(models_dir / final_cfg["base_models"]["xgboost_model_file"])

    with open(models_dir / final_cfg["base_models"]["catboost_config_file"], "r", encoding="utf-8") as f:
        cat_cfg = json.load(f)
    cat_feature_cols = cat_cfg["feature_cols"]

    ref_df = pd.read_csv(reference_path, dtype={"site_id": str})
    pred_df = pd.read_csv(input_path, dtype={"site_id": str})

    for df in [ref_df, pred_df]:
        df["site_id"] = normalize_site_id(df["site_id"])

        if "timestamp" in df.columns:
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

        df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # CatBoost
    _, pred_cat = prepare_cat_frames(ref_df.copy(), pred_df.copy(), cat_feature_cols)
    cat_scores = cat_model.predict_proba(pred_cat)[:, 1]

    # XGBoost
    X_pred_xgb = prepare_xgb_matrices(ref_df.copy(), pred_df.copy())
    xgb_scores = xgb_model.predict_proba(X_pred_xgb)[:, 1]

    # Ensemble
    ensemble_scores = cat_weight * cat_scores + xgb_weight * xgb_scores
    predictions = (ensemble_scores >= threshold).astype(int)

    out_cols = [c for c in ["site_id", "timestamp", "site_name", "river_name", "state", "region"] if c in pred_df.columns]
    out = pred_df[out_cols].copy()
    out["cat_score"] = cat_scores
    out["xgb_score"] = xgb_scores
    out["ensemble_score"] = ensemble_scores
    out["prediction"] = predictions
    out["decision_threshold"] = threshold
    out = add_risk_bucket(out)

    out.to_csv(output_path, index=False)

    print("✅ Final ensemble deployment prediction completed.")
    print(f"Saved predictions to: {output_path}")
    print(f"Rows scored: {len(out)}")

    print("\nPrediction distribution:")
    print(out["prediction"].value_counts(dropna=False).to_string())

    print("\nRisk bucket distribution:")
    print(out["risk_bucket"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()