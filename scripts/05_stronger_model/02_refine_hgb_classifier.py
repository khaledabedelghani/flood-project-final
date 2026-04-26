from pathlib import Path
import pandas as pd
import joblib
import numpy as np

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


def find_best_threshold(y_true: pd.Series, y_score: np.ndarray) -> tuple[float, float, float, float]:
    best_threshold = 0.50
    best_f1 = -1.0
    best_precision = -1.0
    best_recall = -1.0

    for threshold in np.arange(0.50, 0.951, 0.01):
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

    return best_threshold, best_f1, best_precision, best_recall


def make_model(params: dict) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    learning_rate=params["learning_rate"],
                    max_depth=params["max_depth"],
                    max_iter=params["max_iter"],
                    min_samples_leaf=params["min_samples_leaf"],
                    l2_regularization=params["l2_regularization"],
                    max_leaf_nodes=params["max_leaf_nodes"],
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=20,
                    random_state=42,
                ),
            ),
        ]
    )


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

    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)

    candidate_configs = [
        {
            "config_name": "hgb_cfg_1",
            "learning_rate": 0.05,
            "max_depth": 6,
            "max_iter": 300,
            "min_samples_leaf": 50,
            "l2_regularization": 0.1,
            "max_leaf_nodes": 31,
        },
        {
            "config_name": "hgb_cfg_2",
            "learning_rate": 0.03,
            "max_depth": 6,
            "max_iter": 500,
            "min_samples_leaf": 20,
            "l2_regularization": 0.0,
            "max_leaf_nodes": 31,
        },
        {
            "config_name": "hgb_cfg_3",
            "learning_rate": 0.03,
            "max_depth": 8,
            "max_iter": 400,
            "min_samples_leaf": 30,
            "l2_regularization": 0.1,
            "max_leaf_nodes": 63,
        },
        {
            "config_name": "hgb_cfg_4",
            "learning_rate": 0.02,
            "max_depth": 8,
            "max_iter": 600,
            "min_samples_leaf": 20,
            "l2_regularization": 0.0,
            "max_leaf_nodes": 63,
        },
    ]

    leaderboard_rows = []
    best_bundle = None

    X_val = val_df[feature_cols]
    y_val = val_df["label_exceed_24h"].astype(int)

    for cfg in candidate_configs:
        print(f"\nTraining {cfg['config_name']} ...")

        model = make_model(cfg)
        model.fit(X_train, y_train, classifier__sample_weight=sample_weight)

        val_scores = model.predict_proba(X_val)[:, 1]
        val_pr_auc = average_precision_score(y_val, val_scores)
        best_threshold, best_val_f1, best_val_precision, best_val_recall = find_best_threshold(y_val, val_scores)

        leaderboard_rows.append(
            {
                "config_name": cfg["config_name"],
                "learning_rate": cfg["learning_rate"],
                "max_depth": cfg["max_depth"],
                "max_iter": cfg["max_iter"],
                "min_samples_leaf": cfg["min_samples_leaf"],
                "l2_regularization": cfg["l2_regularization"],
                "max_leaf_nodes": cfg["max_leaf_nodes"],
                "best_threshold": best_threshold,
                "validation_f1": best_val_f1,
                "validation_precision": best_val_precision,
                "validation_recall": best_val_recall,
                "validation_pr_auc": val_pr_auc,
            }
        )

        current_key = (best_val_f1, val_pr_auc, best_val_precision)
        if best_bundle is None or current_key > best_bundle["selection_key"]:
            best_bundle = {
                "config": cfg,
                "model": model,
                "threshold": best_threshold,
                "selection_key": current_key,
            }

        print(
            f"  best threshold={best_threshold:.2f} | "
            f"val_f1={best_val_f1:.6f} | "
            f"val_precision={best_val_precision:.6f} | "
            f"val_recall={best_val_recall:.6f} | "
            f"val_pr_auc={val_pr_auc:.6f}"
        )

    leaderboard_df = pd.DataFrame(leaderboard_rows).sort_values(
        ["validation_f1", "validation_pr_auc", "validation_precision"],
        ascending=False,
    ).reset_index(drop=True)

    best_model = best_bundle["model"]
    best_cfg = best_bundle["config"]
    best_threshold = best_bundle["threshold"]

    val_metrics, val_preds = evaluate_split(val_df, best_model, feature_cols, "validation", best_threshold)
    test_metrics, test_preds = evaluate_split(test_df, best_model, feature_cols, "test", best_threshold)

    metrics_df = pd.DataFrame([val_metrics, test_metrics])

    model_path = models_dir / "hgb_refined_candidate_v1.joblib"
    metrics_path = results_dir / "hgb_refined_metrics_v1.csv"
    leaderboard_path = results_dir / "hgb_refined_leaderboard_v1.csv"
    val_preds_path = results_dir / "hgb_refined_validation_predictions_v1.csv"
    test_preds_path = results_dir / "hgb_refined_test_predictions_v1.csv"
    config_path = models_dir / "hgb_refined_candidate_v1_config.json"

    joblib.dump(best_model, model_path)
    metrics_df.to_csv(metrics_path, index=False)
    leaderboard_df.to_csv(leaderboard_path, index=False)
    val_preds.to_csv(val_preds_path, index=False)
    test_preds.to_csv(test_preds_path, index=False)

    config_to_save = {
        "selected_config": best_cfg,
        "selected_threshold": best_threshold,
        "feature_count": len(feature_cols),
        "feature_cols": feature_cols,
    }
    pd.Series(config_to_save).to_json(config_path, indent=2)

    print("\n✅ Refined HGB search completed successfully.")
    print(f"Best config: {best_cfg['config_name']}")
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
    print(f"\nNumber of features used: {len(feature_cols)}")


if __name__ == "__main__":
    main()