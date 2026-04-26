from pathlib import Path
import pandas as pd
import joblib

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)


DROP_FEATURES = {
    "stage_to_threshold_ratio",
    "threshold_gap",
    "near_threshold_flag",
}


def compute_metrics(y_true: pd.Series, y_pred: pd.Series, y_score: pd.Series) -> dict:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
    }


def prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    feature_cols = [c for c in df.columns if c not in {"site_id", "timestamp", "label_exceed_24h"}]
    feature_cols = [c for c in feature_cols if c not in DROP_FEATURES]

    X = df[feature_cols].copy()
    y = df["label_exceed_24h"].astype(int)
    return X, y


def choose_best_threshold(y_true: pd.Series, y_score: pd.Series) -> tuple[float, pd.DataFrame]:
    threshold_grid = [round(x, 2) for x in [i / 100 for i in range(10, 91, 5)]]

    rows = []
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in threshold_grid:
        y_pred = (y_score >= threshold).astype(int)
        metrics = compute_metrics(y_true, y_pred, y_score)
        metrics["threshold"] = threshold
        rows.append(metrics)

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_threshold = threshold

    threshold_df = pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)
    return best_threshold, threshold_df


def evaluate_split(
    model: Pipeline,
    df: pd.DataFrame,
    split_name: str,
    threshold: float,
) -> tuple[pd.DataFrame, dict]:
    X, y = prepare_xy(df)

    y_score = model.predict_proba(X)[:, 1]
    y_pred = (y_score >= threshold).astype(int)

    metrics = compute_metrics(y, y_pred, y_score)
    metrics["split"] = split_name
    metrics["threshold"] = threshold

    pred_df = pd.DataFrame(
        {
            "site_id": df["site_id"],
            "timestamp": df["timestamp"],
            "label_exceed_24h": y,
            "score": y_score,
            "prediction": y_pred,
        }
    )

    return pred_df, metrics


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    processed_dir = project_root / "data" / "processed"
    results_dir = project_root / "data" / "results"
    models_dir = project_root / "models"

    train_path = processed_dir / "train_model_dataset_v1.csv"
    valid_path = processed_dir / "validation_model_dataset_v1.csv"
    test_path = processed_dir / "test_model_dataset_v1.csv"

    model_out = models_dir / "logistic_no_threshold_context_v1.joblib"
    metrics_out = results_dir / "logistic_no_threshold_context_metrics_v1.csv"
    valid_pred_out = results_dir / "logistic_no_threshold_context_validation_predictions_v1.csv"
    test_pred_out = results_dir / "logistic_no_threshold_context_test_predictions_v1.csv"
    threshold_scan_out = results_dir / "logistic_no_threshold_context_threshold_scan_v1.csv"

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_path, dtype={"site_id": str})
    valid_df = pd.read_csv(valid_path, dtype={"site_id": str})
    test_df = pd.read_csv(test_path, dtype={"site_id": str})

    for df in [train_df, valid_df, test_df]:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    X_train, y_train = prepare_xy(train_df)
    X_valid, y_valid = prepare_xy(valid_df)

    print("Number of features after dropping threshold-context columns:", X_train.shape[1])

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    solver="lbfgs",
                    n_jobs=None,
                ),
            ),
        ]
    )

    print("Training logistic regression without threshold-context features...")
    model.fit(X_train, y_train)

    valid_scores = model.predict_proba(X_valid)[:, 1]
    best_threshold, threshold_scan_df = choose_best_threshold(y_valid, valid_scores)
    threshold_scan_df.to_csv(threshold_scan_out, index=False)

    print(f"Best validation threshold by F1: {best_threshold}")

    valid_preds, valid_metrics = evaluate_split(model, valid_df, "validation", best_threshold)
    test_preds, test_metrics = evaluate_split(model, test_df, "test", best_threshold)

    metrics_df = pd.DataFrame([valid_metrics, test_metrics])

    joblib.dump(model, model_out)
    metrics_df.to_csv(metrics_out, index=False)
    valid_preds.to_csv(valid_pred_out, index=False)
    test_preds.to_csv(test_pred_out, index=False)

    print("✅ Logistic ablation completed successfully.")
    print(f"Saved model to: {model_out}")
    print(f"Saved metrics to: {metrics_out}")
    print(f"Saved threshold scan to: {threshold_scan_out}")
    print(f"Saved validation predictions to: {valid_pred_out}")
    print(f"Saved test predictions to: {test_pred_out}")
    print("\nMetrics summary:")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()