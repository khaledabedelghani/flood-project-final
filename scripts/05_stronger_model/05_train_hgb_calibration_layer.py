from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"site_id": str})
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    return df


def find_best_threshold(y_true: pd.Series, y_score: np.ndarray):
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

    preds = df[["site_id", "timestamp", "label_exceed_24h", "hgb_score"]].copy()
    preds["prediction"] = y_pred
    preds["score"] = y_score

    return metrics, preds


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    processed_dir = project_root / "data" / "processed"
    results_dir = project_root / "data" / "results"
    models_dir = project_root / "models"

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    train_path = processed_dir / "train_calibration_dataset_v1.csv"
    val_path = processed_dir / "validation_calibration_dataset_v1.csv"
    test_path = processed_dir / "test_calibration_dataset_v1.csv"

    train_df = load_dataset(train_path)
    val_df = load_dataset(val_path)
    test_df = load_dataset(test_path)

    feature_cols = [
        c for c in train_df.columns
        if c not in ["site_id", "timestamp", "region", "label_exceed_24h"]
    ]

    X_train = train_df[feature_cols]
    y_train = train_df["label_exceed_24h"].astype(int)

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=3000, class_weight="balanced")),
        ]
    )

    model.fit(X_train, y_train)

    val_scores = model.predict_proba(val_df[feature_cols])[:, 1]
    best_threshold, best_val_f1 = find_best_threshold(
        val_df["label_exceed_24h"].astype(int),
        val_scores,
    )

    val_metrics, val_preds = evaluate_split(val_df, model, feature_cols, "validation", best_threshold)
    test_metrics, test_preds = evaluate_split(test_df, model, feature_cols, "test", best_threshold)

    metrics_df = pd.DataFrame([val_metrics, test_metrics])

    model_path = models_dir / "hgb_calibration_layer_v1.joblib"
    config_path = models_dir / "hgb_calibration_layer_v1_config.json"
    metrics_path = results_dir / "hgb_calibration_metrics_v1.csv"
    val_preds_path = results_dir / "hgb_calibration_validation_predictions_v1.csv"
    test_preds_path = results_dir / "hgb_calibration_test_predictions_v1.csv"

    joblib.dump(model, model_path)
    metrics_df.to_csv(metrics_path, index=False)
    val_preds.to_csv(val_preds_path, index=False)
    test_preds.to_csv(test_preds_path, index=False)

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_threshold": best_threshold,
                "best_validation_f1": best_val_f1,
                "feature_cols": feature_cols,
                "feature_count": len(feature_cols),
            },
            f,
            indent=2,
        )

    print("✅ HGB calibration layer trained successfully.")
    print(f"Saved model to: {model_path}")
    print(f"Saved config to: {config_path}")
    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved validation predictions to: {val_preds_path}")
    print(f"Saved test predictions to: {test_preds_path}")
    print(f"\nBest validation threshold: {best_threshold}")
    print(f"Best validation F1 during tuning: {best_val_f1:.6f}")
    print("\nMetrics:")
    print(metrics_df.to_string(index=False))
    print(f"\nNumber of calibration features used: {len(feature_cols)}")
    print("Calibration feature columns:")
    print(feature_cols)


if __name__ == "__main__":
    main()