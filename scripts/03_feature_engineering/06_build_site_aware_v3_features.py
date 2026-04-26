from pathlib import Path
import numpy as np
import pandas as pd


def normalize_site_id(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(".0", "", regex=False)
        .str.zfill(8)
    )


def safe_divide(num: pd.Series, den: pd.Series) -> pd.Series:
    num = pd.to_numeric(num, errors="coerce")
    den = pd.to_numeric(den, errors="coerce")
    return num / den.where(den.abs() > 1e-9, np.nan)


def safe_log1p(series: pd.Series) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce")
    x = x.where(x >= 0, np.nan)
    return np.log1p(x)


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    input_path = project_root / "data" / "processed" / "master_dataset_v2.csv"
    output_path = project_root / "data" / "processed" / "master_dataset_v3.csv"

    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    numeric_cols = [
        "stage_now",
        "discharge_now",
        "target_threshold_ft",
        "action_stage_ft",
        "rain_1d",
        "rain_3d",
        "rain_7d",
        "rain_14d",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Action-stage features
    if "action_stage_ft" not in df.columns:
        df["action_stage_ft"] = np.nan

    df["has_action_stage"] = df["action_stage_ft"].notna().astype(int)
    df["stage_to_action_ratio"] = safe_divide(df["stage_now"], df["action_stage_ft"])
    df["action_gap"] = df["action_stage_ft"] - df["stage_now"]

    # Log features
    df["log1p_discharge_now"] = safe_log1p(df["discharge_now"])
    df["log1p_rain_1d"] = safe_log1p(df["rain_1d"])
    df["log1p_rain_3d"] = safe_log1p(df["rain_3d"])
    df["log1p_rain_7d"] = safe_log1p(df["rain_7d"])
    df["log1p_rain_14d"] = safe_log1p(df["rain_14d"])

    # Site encoding
    site_dummies = pd.get_dummies(df["site_id"], prefix="site", dtype=int)
    df = pd.concat([df, site_dummies], axis=1)

    # Replace infinities if any slipped through
    df = df.replace([np.inf, -np.inf], np.nan)

    df = df.sort_values(["site_id", "timestamp"]).reset_index(drop=True)
    df.to_csv(output_path, index=False)

    print("✅ Site-aware v3 features built successfully.")
    print(f"Saved to: {output_path}")
    print(f"Rows: {len(df)}")
    print(f"Unique sites: {df['site_id'].nunique()}")
    print(f"Number of site dummy columns: {site_dummies.shape[1]}")


if __name__ == "__main__":
    main()