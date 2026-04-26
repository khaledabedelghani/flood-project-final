from pathlib import Path

import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Flood Alert Demo",
    page_icon="🌊",
    layout="wide"
)


@st.cache_data
def load_predictions():
    project_root = Path(__file__).resolve().parents[1]
    pred_path = (
        project_root
        / "data"
        / "results"
        / "deployment_outputs"
        / "final_ensemble_predictions.csv"
    )

    if not pred_path.exists():
        st.error(f"Prediction file not found:\n{pred_path}")
        st.stop()

    df = pd.read_csv(pred_path)

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    if "site_id" in df.columns:
        df["site_id"] = (
            df["site_id"]
            .astype(str)
            .str.replace(".0", "", regex=False)
            .str.zfill(8)
        )

    required_cols = ["ensemble_score", "prediction", "risk_bucket"]
    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        st.error(f"Missing required columns in prediction file: {missing}")
        st.stop()

    return df


def make_site_label(row):
    parts = []

    if "site_id" in row and pd.notna(row["site_id"]):
        parts.append(str(row["site_id"]))

    if "site_name" in row and pd.notna(row["site_name"]):
        parts.append(str(row["site_name"]))

    if "river_name" in row and pd.notna(row["river_name"]):
        parts.append(str(row["river_name"]))

    if "state" in row and pd.notna(row["state"]):
        parts.append(str(row["state"]))

    return " | ".join(parts)


def prediction_label(value):
    if int(value) == 1:
        return "Class 1 — Flood Exceedance Alert"
    return "Class 0 — No Flood Exceedance"


def watch_level_explanation(bucket):
    bucket = str(bucket).lower()

    explanations = {
        "low": "Low watch level: the model score is far from the final alert threshold.",
        "moderate": "Moderate watch level: the site should be watched, but it has not crossed the final alert threshold.",
        "high": "High watch level: the model score is close to the final alert threshold.",
        "critical": "Critical watch level: the model score is in the strongest monitoring region."
    }

    return explanations.get(bucket, "Watch-level explanation not available.")


def safe_display_dataframe(frame):
    display_frame = frame.copy()

    for col in display_frame.columns:
        if pd.api.types.is_datetime64_any_dtype(display_frame[col]):
            display_frame[col] = display_frame[col].astype(str)

    return display_frame


df = load_predictions()

st.title("🌊 Operational Flood Alert Demo — CatBoost-XGBoost Ensemble")

st.write(
    "This demo reads the final deployment predictions produced by the approved "
    "CatBoost-XGBoost ensemble model. It shows the final predicted class, watch level, "
    "ensemble score, decision threshold, and site-level alert behavior for each river gauge."
)

st.caption(
    "Final alert rule: Class 1 is assigned only when ensemble_score >= 0.805. "
    "LOW, MODERATE, HIGH, and CRITICAL are watch levels, not the final alert class."
)

st.divider()

site_col = "site_id" if "site_id" in df.columns else None

if site_col is None:
    st.error("No site_id column found in predictions.")
    st.stop()

if "timestamp" in df.columns:
    df_sorted = df.sort_values("timestamp")
else:
    df_sorted = df.copy()

site_meta = (
    df_sorted
    .groupby(site_col, as_index=False)
    .tail(1)
    .copy()
)

site_meta["site_label"] = site_meta.apply(make_site_label, axis=1)
site_options = site_meta.sort_values("site_label")["site_label"].tolist()

st.sidebar.header("Site Selection")
selected_label = st.sidebar.selectbox("Choose a gauge/site", site_options)

selected_site_id = site_meta.loc[
    site_meta["site_label"] == selected_label,
    site_col
].iloc[0]

site_df = df[df[site_col] == selected_site_id].copy()

if "timestamp" in site_df.columns:
    site_df = site_df.sort_values("timestamp")

latest = site_df.tail(1).iloc[0]

# ---------------------------
# Latest selected-site prediction
# ---------------------------
st.subheader("Latest Site Prediction")

col1, col2, col3, col4, col5 = st.columns(5)

latest_score = float(latest["ensemble_score"])
latest_pred = int(latest["prediction"])
latest_bucket = str(latest["risk_bucket"])

threshold = None
if "decision_threshold" in latest.index and pd.notna(latest["decision_threshold"]):
    threshold = float(latest["decision_threshold"])
else:
    threshold = 0.805

score_gap = threshold - latest_score

with col1:
    st.metric("Final Class", prediction_label(latest_pred))

with col2:
    st.metric("Numeric Prediction", latest_pred)

with col3:
    st.metric("Watch Level", latest_bucket.upper())

with col4:
    st.metric("Ensemble Score", f"{latest_score:.4f}")

with col5:
    st.metric("Threshold", f"{threshold:.3f}")

if latest_score >= threshold:
    st.success(
        f"Decision rule: {latest_score:.4f} >= {threshold:.3f}, so the final class is 1."
    )
else:
    st.info(
        f"Decision rule: {latest_score:.4f} < {threshold:.3f}, so the final class is 0. "
        f"The score is {score_gap:.4f} below the alert threshold."
    )

st.warning(watch_level_explanation(latest_bucket))

# ---------------------------
# Selected site details
# ---------------------------
st.subheader("Selected Site Information")

site_info_cols = [
    c for c in [
        "site_id",
        "timestamp",
        "site_name",
        "river_name",
        "state",
        "region"
    ]
    if c in site_df.columns
]

site_info_table = latest[site_info_cols].astype(str).to_frame(name="Latest Value")
st.table(site_info_table)

# ---------------------------
# Latest class for all sites
# ---------------------------
st.subheader("Latest Class by Site")

latest_by_site = (
    df_sorted
    .groupby(site_col, as_index=False)
    .tail(1)
    .copy()
)

latest_by_site["predicted_class_label"] = latest_by_site["prediction"].apply(
    prediction_label
)

latest_cols = [
    c for c in [
        "site_id",
        "site_name",
        "river_name",
        "state",
        "region",
        "ensemble_score",
        "decision_threshold",
        "prediction",
        "predicted_class_label",
        "risk_bucket",
        "timestamp"
    ]
    if c in latest_by_site.columns
]

latest_class_table = latest_by_site[latest_cols].copy()

latest_class_table["ensemble_score"] = latest_class_table["ensemble_score"].round(4)

if "decision_threshold" in latest_class_table.columns:
    latest_class_table["decision_threshold"] = latest_class_table["decision_threshold"].round(3)

if "timestamp" in latest_class_table.columns:
    latest_class_table["timestamp"] = latest_class_table["timestamp"].astype(str)

latest_class_table = latest_class_table.sort_values(
    ["prediction", "ensemble_score"],
    ascending=[False, False]
)

st.write(
    "This table shows the latest predicted class for every gauge site. "
    "If all sites are Class 0, it means the latest snapshot has no active flood exceedance alerts."
)

st.table(latest_class_table)

class_counts = (
    latest_class_table["predicted_class_label"]
    .value_counts()
    .rename_axis("Predicted Class")
    .reset_index(name="Number of Sites")
)

st.write("Class summary across latest site snapshot:")
st.table(class_counts)

# ---------------------------
# Highest current risk sites
# ---------------------------
st.subheader("Highest Current Watch-Level Sites")

current_risk_cols = [
    c for c in [
        "site_id",
        "site_name",
        "river_name",
        "state",
        "ensemble_score",
        "decision_threshold",
        "risk_bucket",
        "predicted_class_label",
        "timestamp"
    ]
    if c in latest_class_table.columns
]

highest_current_risk = (
    latest_class_table[current_risk_cols]
    .sort_values("ensemble_score", ascending=False)
    .head(10)
    .copy()
)

st.write(
    "Even when the latest final class is 0, this ranking shows which sites are closest "
    "to the final alert threshold at the latest available timestamp."
)

st.table(highest_current_risk)

# ---------------------------
# Explicit Class 1 examples
# ---------------------------
st.subheader("Class 1 Alert Examples")

positive_examples = df[df["prediction"] == 1].copy()

st.write(
    "The latest snapshot may contain only Class 0 sites, but the full deployment history "
    "contains Class 1 alerts. This table shows examples where the final model actually "
    "crossed the decision threshold and produced a flood exceedance alert."
)

if len(positive_examples) == 0:
    st.warning("No Class 1 examples were found in the deployment prediction file.")
else:
    alert_cols = [
        c for c in [
            "site_id",
            "timestamp",
            "site_name",
            "river_name",
            "state",
            "region",
            "ensemble_score",
            "decision_threshold",
            "prediction",
            "risk_bucket"
        ]
        if c in positive_examples.columns
    ]

    positive_examples["predicted_class_label"] = positive_examples["prediction"].apply(
        prediction_label
    )

    if "predicted_class_label" not in alert_cols:
        alert_cols.append("predicted_class_label")

    positive_display = positive_examples[alert_cols].copy()

    if "ensemble_score" in positive_display.columns:
        positive_display["ensemble_score"] = positive_display["ensemble_score"].round(4)

    if "decision_threshold" in positive_display.columns:
        positive_display["decision_threshold"] = positive_display["decision_threshold"].round(3)

    if "timestamp" in positive_display.columns:
        positive_display["timestamp"] = positive_display["timestamp"].astype(str)

    positive_display = positive_display.sort_values(
        ["ensemble_score"],
        ascending=False
    )

    st.metric("Total Class 1 Alert Rows", f"{len(positive_examples):,}")
    st.dataframe(positive_display.head(50), width="stretch")

# ---------------------------
# Score trend
# ---------------------------
st.subheader("Model Score Trend for Selected Site")

trend_cols = ["timestamp", "ensemble_score"]

if "decision_threshold" in site_df.columns:
    trend_cols.append("decision_threshold")

trend_df = site_df[trend_cols].dropna().tail(300).copy()

if "timestamp" in trend_df.columns and len(trend_df) > 0:
    trend_df = trend_df.set_index("timestamp")
    st.line_chart(trend_df)
else:
    st.warning("No valid timestamp data available for the trend chart.")

# ---------------------------
# Risk/watch-level distribution
# ---------------------------
st.subheader("Watch-Level Distribution for Selected Site")

bucket_counts = (
    site_df["risk_bucket"]
    .value_counts(dropna=False)
    .rename_axis("watch_level")
    .reset_index(name="count")
)

st.table(bucket_counts)

# ---------------------------
# Recent selected-site predictions
# ---------------------------
st.subheader("Recent Predictions for Selected Site")

display_cols = [
    c for c in [
        "site_id",
        "timestamp",
        "site_name",
        "river_name",
        "state",
        "region",
        "cat_score",
        "xgb_score",
        "ensemble_score",
        "decision_threshold",
        "prediction",
        "risk_bucket"
    ]
    if c in site_df.columns
]

recent_df = site_df[display_cols].tail(50).copy()
recent_df = safe_display_dataframe(recent_df)

st.dataframe(recent_df, width="stretch")

# ---------------------------
# Global deployment summary
# ---------------------------
st.divider()
st.subheader("Global Deployment Summary")

total_rows = len(df)
positive_rows = int((df["prediction"] == 1).sum())
negative_rows = int((df["prediction"] == 0).sum())
positive_rate = positive_rows / total_rows if total_rows else 0

critical_rows = int(
    (df["risk_bucket"].astype(str).str.lower() == "critical").sum()
)

high_or_critical_rows = int(
    df["risk_bucket"]
    .astype(str)
    .str.lower()
    .isin(["high", "critical"])
    .sum()
)

g1, g2, g3, g4, g5 = st.columns(5)

with g1:
    st.metric("Rows Scored", f"{total_rows:,}")

with g2:
    st.metric("Class 0 Rows", f"{negative_rows:,}")

with g3:
    st.metric("Class 1 Rows", f"{positive_rows:,}")

with g4:
    st.metric("Class 1 Rate", f"{positive_rate:.2%}")

with g5:
    st.metric("High/Critical Watch Rows", f"{high_or_critical_rows:,}")

st.write("Critical watch-level rows:", f"{critical_rows:,}")

# ---------------------------
# Historical alert evidence
# ---------------------------
st.subheader("Historical Alert Evidence by Site")

historical_summary = (
    df.assign(
        is_positive=(df["prediction"] == 1).astype(int),
        is_critical=(
            df["risk_bucket"]
            .astype(str)
            .str.lower()
            .eq("critical")
            .astype(int)
        ),
        is_high_or_critical=(
            df["risk_bucket"]
            .astype(str)
            .str.lower()
            .isin(["high", "critical"])
            .astype(int)
        )
    )
    .groupby(site_col, as_index=False)
    .agg(
        total_rows=("prediction", "size"),
        class_1_rows=("is_positive", "sum"),
        critical_watch_rows=("is_critical", "sum"),
        high_or_critical_watch_rows=("is_high_or_critical", "sum"),
        average_score=("ensemble_score", "mean"),
        max_score=("ensemble_score", "max")
    )
)

historical_summary["class_1_rate"] = (
    historical_summary["class_1_rows"] / historical_summary["total_rows"]
)

if "site_name" in df.columns:
    names = df[[site_col, "site_name"]].drop_duplicates(subset=[site_col])
    historical_summary = historical_summary.merge(names, on=site_col, how="left")

historical_summary = historical_summary.sort_values(
    ["class_1_rows", "critical_watch_rows", "max_score"],
    ascending=False
)

historical_summary["average_score"] = historical_summary["average_score"].round(4)
historical_summary["max_score"] = historical_summary["max_score"].round(4)
historical_summary["class_1_rate"] = historical_summary["class_1_rate"].round(4)

st.write(
    "This table summarizes alert behavior across the full deployment prediction history, "
    "not only the latest timestamp."
)

st.dataframe(
    safe_display_dataframe(historical_summary.head(20)),
    width="stretch"
)

st.caption(
    "Final model: refined CatBoost-XGBoost soft ensemble. "
    "CatBoost weight = 0.6, XGBoost weight = 0.4, decision threshold = 0.805. "
    "Watch levels summarize risk intensity; the final Class 1 alert is triggered only "
    "when the ensemble score crosses the decision threshold."
)