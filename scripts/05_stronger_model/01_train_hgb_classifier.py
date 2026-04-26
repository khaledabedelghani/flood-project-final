from pathlib import Path
import pandas as pd
import joblib

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight


def evaluate_split(
    df: pd.DataFrame,
    model: Pipeline,
    feature_cols: list[str],
    split_name: str,
    threshold: float,
) -> tuple[dict, pd.DataFrame]:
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
        "positive_predictions": int(y_pred.sum()),
        "positive_true": int(y_true.sum()),
        "rows": int(len(df)),
    }

    preds = df[["site_id", "timestamp", "label_exceed_24h"]].copy()
    preds["prediction"] = y_pred
    preds["score"] = y_score

    return metrics, preds


def find_best_threshold(y_true: pd.Series, y_score: pd.Series) -> tuple[float, float]:
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in [i / 100 for i in range(5, 96, 5)]:
        y_pred = (y_score >= threshold).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    return best_threshold, best_f1


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    processed_dir = project_root / "data" / "processed"
    results_dir = project_root / "data" / "results"
    models_dir = project_root / "models"

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    train_path = processed_dir / "train_model_dataset_v1.csv"
    val_path = processed_dir / "validation_model_dataset_v1.csv"
    test_path = processed_dir / "test_model_dataset_v1.csv"

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    feature_cols = [
        c for c in train_df.columns
        if c not in ["site_id", "timestamp", "label_exceed_24h"]
    ]

    X_train = train_df[feature_cols]
    y_train = train_df["label_exceed_24h"].astype(int)

    # Class-balancing weights
    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_depth=6,
                    max_iter=300,
                    min_samples_leaf=50,
                    l2_regularization=0.1,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=20,
                    random_state=42,
                ),
            ),
        ]
    )

    # Fit with sample weights passed to final estimator inside pipeline
    model.fit(X_train, y_train, classifier__sample_weight=sample_weight)

    # Tune threshold on validation
    X_val = val_df[feature_cols]
    y_val = val_df["label_exceed_24h"].astype(int)
    val_scores = model.predict_proba(X_val)[:, 1]

    best_threshold, best_val_f1 = find_best_threshold(y_val, val_scores)

    val_metrics, val_preds = evaluate_split(val_df, model, feature_cols, "validation", best_threshold)
    test_metrics, test_preds = evaluate_split(test_df, model, feature_cols, "test", best_threshold)

    metrics_df = pd.DataFrame([val_metrics, test_metrics])

    model_path = models_dir / "hgb_candidate_v1.joblib"
    metrics_path = results_dir / "hgb_metrics_v1.csv"
    val_preds_path = results_dir / "hgb_validation_predictions_v1.csv"
    test_preds_path = results_dir / "hgb_test_predictions_v1.csv"

    joblib.dump(model, model_path)
    metrics_df.to_csv(metrics_path, index=False)
    val_preds.to_csv(val_preds_path, index=False)
    test_preds.to_csv(test_preds_path, index=False)

    print("✅ HGB classifier trained successfully.")
    print(f"Saved model to: {model_path}")
    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved validation predictions to: {val_preds_path}")
    print(f"Saved test predictions to: {test_preds_path}")
    print(f"\nBest validation threshold: {best_threshold}")
    print(f"Best validation F1 during tuning: {best_val_f1:.6f}")
    print("\nMetrics:")
    print(metrics_df.to_string(index=False))
    print(f"\nNumber of features used: {len(feature_cols)}")


if __name__ == "__main__":
    main()