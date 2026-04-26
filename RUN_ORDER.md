# Run Order

This file explains the official execution order of the flood exceedance forecasting project.

The project predicts whether a river gauge will exceed its flood threshold within the next 24 hours using USGS hydrology data, NOAA precipitation context, engineered time-series features, baseline models, stronger machine-learning models, deployment-style prediction, and monitoring summaries.

---

## 1. Metadata Setup

Run these scripts first:

- python scripts/00_metadata_setup/01_build_core_site_registry.py
- python scripts/00_metadata_setup/02_build_core_weather_map.py

Purpose:

- Define the selected river gauge sites.
- Store site information.
- Link each river site to its weather context.

---

## 2. Data Collection

Run the data collection scripts:

- python scripts/01_data_collection/01_download_usgs_hourly.py
- python scripts/01_data_collection/02_download_noaa_daily_prcp.py

Purpose:

- Download USGS river stage and discharge observations.
- Download NOAA precipitation records.
- Store the raw data for later cleaning and modeling.

---

## 3. Data Cleaning and Alignment

Run the cleaning and alignment scripts:

- python scripts/02_data_cleaning_alignment/01_clean_usgs_hourly.py
- python scripts/02_data_cleaning_alignment/02_clean_noaa_daily_prcp.py
- python scripts/02_data_cleaning_alignment/03_align_hourly_with_daily_weather.py
- python scripts/02_data_cleaning_alignment/04_audit_aligned_dataset.py

Purpose:

- Clean raw USGS hydrology observations.
- Clean raw NOAA precipitation records.
- Align hourly river observations with daily weather context.
- Check missingness, site coverage, and timestamp coverage.

---

## 4. Feature Engineering

Run the feature engineering scripts:

- python scripts/03_feature_engineering/01_build_target_24h.py
- python scripts/03_feature_engineering/02_build_hydrologic_features.py
- python scripts/03_feature_engineering/03_build_weather_features.py
- python scripts/03_feature_engineering/04_build_context_features.py
- python scripts/03_feature_engineering/05_feature_upgrade_for_hgb.py

Purpose:

- Build the 24-hour future flood exceedance target.
- Build lagged river features.
- Build rolling-window summaries.
- Build rate-of-change features.
- Build rainfall-window features.
- Build threshold-context features.

---

## 5. Baseline Models

Run the baseline scripts:

- python scripts/04_baselines/01_filter_valid_rows.py
- python scripts/04_baselines/02_create_time_splits.py
- python scripts/04_baselines/03_prepare_model_matrices.py
- python scripts/04_baselines/04_train_persistence_baseline.py
- python scripts/04_baselines/05_train_logistic_regression.py

Purpose:

- Keep only valid model rows.
- Create forward-looking train, validation, and test splits.
- Train simple reference models.
- Check whether stronger models are truly improving over simple baselines.

---

## 6. Stronger Models

Run the stronger model scripts:

- python scripts/05_stronger_model/09_train_catboost_v1.py
- python scripts/05_stronger_model/10_train_xgboost_v1.py
- python scripts/05_stronger_model/12_train_cat_xgb_ensemble.py
- python scripts/05_stronger_model/13_refine_top_ensemble_blends.py
- python scripts/05_stronger_model/19_select_final_model.py

Purpose:

- Train CatBoost.
- Train XGBoost.
- Combine CatBoost and XGBoost into a soft ensemble.
- Refine ensemble weights and decision thresholds.
- Select the approved final model.

---

## 7. Final Evaluation

Run the final evaluation scripts:

- python scripts/06_evaluation/03_build_final_evaluation_assets.py
- python scripts/06_evaluation/04_build_final_evaluation_plots.py

Purpose:

- Build final prediction files.
- Build model comparison summaries.
- Build confusion matrix summaries.
- Build per-site evaluation.
- Build score summaries and risk bucket summaries.
- Generate final evaluation plots.

---

## 8. Deployment-Style Prediction

Run the deployment script:

- python scripts/07_deployment/03_deploy_final_ensemble_predictor.py

Purpose:

- Apply the final CatBoost-XGBoost ensemble.
- Generate deployment-style predictions.
- Output the CatBoost score, XGBoost score, ensemble score, binary alert, and risk bucket.

---

## 9. Monitoring

Run the monitoring scripts:

- python scripts/08_monitoring/03_build_monitoring_template.py
- python scripts/08_monitoring/04_build_monitoring_plots.py

Purpose:

- Summarize prediction rates.
- Summarize risk bucket distribution.
- Summarize site-level alert counts.
- Check missingness.
- Generate monitoring plots.

---

## 10. Final Approved Model

The final approved model is:

refined_catboost_xgboost_ensemble

Model family:

stacked_soft_ensemble

Base models:

catboost_v1 + xgboost_v1

Ensemble weights:

- CatBoost weight = 0.6
- XGBoost weight = 0.4

Decision threshold:

0.805

Final test performance:

- Precision = 0.920716
- Recall = 0.626572
- F1-score = 0.745685
- PR-AUC = 0.743295
- ROC-AUC = 0.943938

---

## 11. Important Final Files

Final model configuration:

- models/final_model_config.json

Final model summary:

- data/results/final_model_summary.csv

Final evaluation outputs:

- data/results/final_evaluation/

Deployment output:

- data/results/deployment_outputs/final_ensemble_predictions.csv

Monitoring outputs:

- data/results/monitoring/

---

## 12. Notes

This file is a guide for understanding and reproducing the official final path of the project.

Older experiments, such as HGB variants and sequence CNN trials, are kept as experimental evidence, but the official final model is the refined CatBoost-XGBoost ensemble.