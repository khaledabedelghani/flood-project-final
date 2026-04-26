from pathlib import Path
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score


def evaluate_split(df: pd.DataFrame, split_name: str) -> tuple[dict, pd.DataFrame]:
    y_true = df["label_exceed_24h"].astype(int)
    y_pred = df["near_threshold_flag"].astype(int)
    y_score = df["stage_to_threshold_ratio"].fillna(0)

    metrics = {
        "split": split_name,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, y_score),
        "positive_predictions": int(y_pred.sum()),
        "positive_true": int(y_true.sum()),
        "rows": int(len(df)),
    }

    preds = df[["site_id", "timestamp", "label_exceed_24h", "near_threshold_flag", "stage_to_threshold_ratio"]].copy()
    preds = preds.rename(columns={
        "near_threshold_flag": "prediction",
        "stage_to_threshold_ratio": "score"
    })

    return metrics, preds


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    processed_dir = project_root / "data" / "processed"
    results_dir = project_root / "data" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    train_path = processed_dir / "train_model_dataset_v1.csv"
    val_path = processed_dir / "validation_model_dataset_v1.csv"
    test_path = processed_dir / "test_model_dataset_v1.csv"

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    val_metrics, val_preds = evaluate_split(val_df, "validation")
    test_metrics, test_preds = evaluate_split(test_df, "test")

    metrics_df = pd.DataFrame([val_metrics, test_metrics])

    metrics_path = results_dir / "persistence_metrics_v1.csv"
    val_preds_path = results_dir / "persistence_validation_predictions_v1.csv"
    test_preds_path = results_dir / "persistence_test_predictions_v1.csv"

    metrics_df.to_csv(metrics_path, index=False)
    val_preds.to_csv(val_preds_path, index=False)
    test_preds.to_csv(test_preds_path, index=False)

    print("✅ Persistence baseline trained/evaluated successfully.")
    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved validation predictions to: {val_preds_path}")
    print(f"Saved test predictions to: {test_preds_path}")
    print("\nMetrics:")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()