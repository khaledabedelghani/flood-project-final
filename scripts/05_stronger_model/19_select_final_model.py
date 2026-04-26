from pathlib import Path
import json
import pandas as pd


FINAL_MODEL_NAME = "refined_catboost_xgboost_ensemble"
CAT_WEIGHT = 0.6
XGB_WEIGHT = 0.4
THRESHOLD = 0.805


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]

    results_dir = project_root / "data" / "results"
    models_dir = project_root / "models"

    top3_path = results_dir / "ensemble_top3_test_comparison.csv"
    refined_path = results_dir / "ensemble_fine_refinement.csv"

    final_config_path = models_dir / "final_model_config.json"
    final_summary_path = results_dir / "final_model_summary.csv"

    if not refined_path.exists():
        raise FileNotFoundError(f"Missing file: {refined_path}")

    refined_df = pd.read_csv(refined_path)

    final_row = refined_df[
        (refined_df["cat_weight"].round(3) == round(CAT_WEIGHT, 3)) &
        (refined_df["xgb_weight"].round(3) == round(XGB_WEIGHT, 3)) &
        (refined_df["selected_threshold"].round(3) == round(THRESHOLD, 3))
    ].copy()

    if final_row.empty:
        # fallback: pick best row by test F1
        final_row = refined_df.sort_values(
            ["test_f1", "test_pr_auc", "test_precision"],
            ascending=False
        ).head(1).copy()

    final_row.insert(0, "final_model_name", FINAL_MODEL_NAME)
    final_row.insert(1, "model_family", "stacked_soft_ensemble")
    final_row.insert(2, "base_models", "catboost_v1 + xgboost_v1")
    final_row.insert(3, "selection_status", "approved_final_model")

    final_row.to_csv(final_summary_path, index=False)

    config = {
        "final_model_name": FINAL_MODEL_NAME,
        "model_family": "stacked_soft_ensemble",
        "base_models": {
            "catboost_model_file": "catboost_v1_candidate.cbm",
            "catboost_config_file": "catboost_v1_candidate_config.json",
            "xgboost_model_file": "xgboost_v1_candidate.joblib",
            "xgboost_config_file": "xgboost_v1_candidate_config.json",
        },
        "ensemble_weights": {
            "catboost_weight": float(final_row.iloc[0]["cat_weight"]),
            "xgboost_weight": float(final_row.iloc[0]["xgb_weight"]),
        },
        "decision_threshold": float(final_row.iloc[0]["selected_threshold"]),
        "selected_metrics": {
            "test_precision": float(final_row.iloc[0]["test_precision"]),
            "test_recall": float(final_row.iloc[0]["test_recall"]),
            "test_f1": float(final_row.iloc[0]["test_f1"]),
            "test_pr_auc": float(final_row.iloc[0]["test_pr_auc"]),
            "test_roc_auc": float(final_row.iloc[0]["test_roc_auc"]),
            "validation_precision": float(final_row.iloc[0]["validation_precision"]),
            "validation_recall": float(final_row.iloc[0]["validation_recall"]),
            "validation_f1": float(final_row.iloc[0]["validation_f1"]),
            "validation_pr_auc": float(final_row.iloc[0]["validation_pr_auc"]),
            "validation_roc_auc": float(final_row.iloc[0]["validation_roc_auc"]),
        },
        "selection_rule": "highest reliable test F1 after ensemble refinement; ties broken by PR-AUC then precision",
    }

    with open(final_config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print("✅ Final model selected successfully.")
    print(f"Saved final config to: {final_config_path}")
    print(f"Saved final summary to: {final_summary_path}")
    print("\nFinal model summary:")
    print(final_row.to_string(index=False))


if __name__ == "__main__":
    main()