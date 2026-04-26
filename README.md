# Real-Time Flood Exceedance Forecasting from Gauges and Weather Data

## 1. Project Overview

This project builds an end-to-end flood exceedance forecasting system. The main goal is to predict whether a selected river gauge will exceed its flood threshold within the next 24 hours using recent river measurements, precipitation context, engineered time-series features, baseline models, stronger machine-learning models, deployment scoring, and monitoring summaries.

The project follows a civil engineering forecasting problem: given what recently happened in the river and in the weather, the system estimates whether the site is approaching a risky threshold.

## 2. Forecasting Task

The selected task is binary flood exceedance classification.

Target question:

Will this river gauge exceed its flood threshold within the next 24 hours?

Target variable:

```text
label_exceed_24h
```

Meaning:

```text
0 = no threshold exceedance within the next 24 hours
1 = threshold exceedance within the next 24 hours
```

## 3. Data Sources

The project uses two main public data sources:

- USGS hydrology observations for river stage and discharge.
- NOAA precipitation data for weather context.

USGS data provides the river behavior, while NOAA precipitation provides rainfall context that may explain future river rise.

## 4. Main Pipeline

The project was built as a complete pipeline:

1. Set up site metadata.
2. Collect USGS hydrology data.
3. Collect NOAA precipitation data.
4. Clean USGS observations.
5. Clean NOAA precipitation records.
6. Align river observations with weather context.
7. Build the 24-hour future exceedance target.
8. Engineer hydrologic, rainfall, threshold, and temporal features.
9. Filter valid training rows.
10. Create forward-looking train, validation, and test splits.
11. Train baseline models.
12. Train stronger machine-learning models.
13. Build and refine the final ensemble.
14. Select the approved final model.
15. Build final evaluation assets and plots.
16. Run deployment-style prediction.
17. Build monitoring summaries and monitoring plots.

## 5. Feature Engineering

The model uses engineered features that summarize recent river and weather behavior.

Main feature groups include:

- Lagged river stage and discharge values.
- Rolling averages and rolling-window summaries.
- Rate-of-change features.
- Cumulative rainfall windows.
- Weather-context indicators.
- Threshold-context features, such as how close the river is to its flood threshold.
- Site and seasonal context features.

These features help the model learn whether the river is stable, rising, falling, or approaching dangerous conditions.

## 6. Temporal Evaluation Strategy

This is a time-series forecasting problem, so random train-test splitting is avoided. The project uses forward-looking splits, meaning the model learns from earlier time periods and is evaluated on later periods.

This is important because a random split could leak future information into training and make the model look stronger than it really is.

## 7. Baseline Models

The project starts with simple baselines before moving to stronger models.

Baseline models include:

- Persistence baseline.
- Logistic regression baseline.

These baselines are important because a complex model is only useful if it clearly improves over simpler references.

## 8. Stronger Models

After the baselines, several stronger models were tested, including:

- HistGradientBoosting models.
- CatBoost.
- XGBoost.
- CatBoost-XGBoost soft ensemble.
- Archived sequence CNN experiments.

The sequence experiments were useful for learning, but they were not approved as the final path because the refined tabular ensemble remained the strongest and most reliable official choice.

## 9. Final Approved Model

The final approved model is:

```text
refined_catboost_xgboost_ensemble
```

Model family:

```text
stacked_soft_ensemble
```

Base models:

```text
catboost_v1 + xgboost_v1
```

Ensemble weights:

```text
CatBoost weight = 0.6
XGBoost weight = 0.4
```

Decision threshold:

```text
0.805
```

Selection rule:

```text
Highest reliable test F1 after ensemble refinement, with ties broken by PR-AUC and then precision.
```

## 10. Final Model Performance

Final test metrics:

| Metric | Value |
|---|---:|
| Precision | 0.920716 |
| Recall | 0.626572 |
| F1-score | 0.745685 |
| PR-AUC | 0.743295 |
| ROC-AUC | 0.943938 |

Validation metrics:

| Metric | Value |
|---|---:|
| Precision | 0.945639 |
| Recall | 0.666913 |
| F1-score | 0.782188 |
| PR-AUC | 0.775819 |
| ROC-AUC | 0.962391 |

The final ensemble was selected because it gave the best reliable balance between precision, recall, F1-score, PR-AUC, and deployment usefulness.

## 11. Important Project Folders

```text
app/
```

Contains application or deployment-related files.

```text
catboost_info/
```

Contains CatBoost training information.

```text
data/
```

Contains raw, interim, processed, result, evaluation, deployment, and monitoring outputs.

```text
metadata/
```

Contains site registry and weather mapping information.

```text
models/
```

Contains trained model files and the final model configuration.

```text
notebooks/
```

Contains exploratory notebooks if used.

```text
reports/
```

Contains report-related material.

```text
scripts/
```

Contains the full project pipeline organized by stage.

## 12. Important Final Files

```text
models/final_model_config.json
```

Stores the final approved model name, model family, base model files, ensemble weights, threshold, metrics, and selection rule.

```text
data/results/final_model_summary.csv
```

Stores the final model summary and final validation/test metrics.

```text
data/results/final_evaluation/
```

Stores final evaluation outputs such as predictions, confusion matrix summary, per-site evaluation, risk bucket summary, score summary, and model comparison tables.

```text
data/results/deployment_outputs/final_ensemble_predictions.csv
```

Stores deployment-style predictions generated by the final ensemble.

```text
data/results/monitoring/
```

Stores monitoring summaries and monitoring-related outputs.

## 13. Official Final Path

The official final path is based on the following key scripts:

```text
scripts/05_stronger_model/09_train_catboost_v1.py
scripts/05_stronger_model/10_train_xgboost_v1.py
scripts/05_stronger_model/12_train_cat_xgb_ensemble.py
scripts/05_stronger_model/13_refine_top_ensemble_blends.py
scripts/05_stronger_model/19_select_final_model.py
scripts/06_evaluation/03_build_final_evaluation_assets.py
scripts/06_evaluation/04_build_final_evaluation_plots.py
scripts/07_deployment/03_deploy_final_ensemble_predictor.py
scripts/08_monitoring/03_build_monitoring_template.py
scripts/08_monitoring/04_build_monitoring_plots.py
```

## 14. How to Run the Final Stages

From the project root, run:

```bash
python scripts/05_stronger_model/19_select_final_model.py
```

Then run:

```bash
python scripts/06_evaluation/03_build_final_evaluation_assets.py
python scripts/06_evaluation/04_build_final_evaluation_plots.py
```

Then run:

```bash
python scripts/07_deployment/03_deploy_final_ensemble_predictor.py
```

Then run:

```bash
python scripts/08_monitoring/03_build_monitoring_template.py
python scripts/08_monitoring/04_build_monitoring_plots.py
```

## 15. Deployment Output

The deployment script applies the final CatBoost-XGBoost ensemble to model-ready rows and produces:

- CatBoost score.
- XGBoost score.
- Final ensemble score.
- Binary prediction.
- Risk bucket.

The risk bucket helps make the model output easier to interpret operationally.

## 16. Monitoring Layer

The monitoring layer summarizes model behavior after deployment-style scoring.

It includes:

- Overall prediction rate.
- Risk bucket distribution.
- Site-level alert counts.
- Score distribution summaries.
- Missingness summaries.
- Monitoring plots.

This provides a practical first monitoring layer that can later be extended into scheduled refreshes and live drift tracking.

## 17. What Is Final and What Is Experimental

Final official model:

```text
refined_catboost_xgboost_ensemble
```

Final official model configuration:

```text
models/final_model_config.json
```

Final official summary:

```text
data/results/final_model_summary.csv
```

Experimental but not final:

```text
HGB variants
Sequence CNN experiments
Earlier threshold/model trials
```

These experiments are kept because they explain how the final decision was reached, but they are not the approved final deployment-style path.

## 18. Final Summary

The final approved model is a refined CatBoost-XGBoost soft ensemble. It was selected after comparing baselines, HGB models, CatBoost, XGBoost, ensemble refinements, and archived sequence experiments.

The final model uses CatBoost with weight 0.6, XGBoost with weight 0.4, and a decision threshold of 0.805. On the final test set, it achieved precision = 0.920716, recall = 0.626572, F1 = 0.745685, PR-AUC = 0.743295, and ROC-AUC = 0.943938.

This makes the project a complete civil engineering machine-learning pipeline: data collection, cleaning, alignment, target construction, feature engineering, baseline modeling, stronger model selection, final evaluation, deployment scoring, and monitoring.