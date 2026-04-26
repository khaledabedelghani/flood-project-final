from pathlib import Path
import pandas as pd


def normalize_site_id(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(".0", "", regex=False)
        .str.zfill(8)
    )


def normalize_parameter_cd(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(".0", "", regex=False)
        .str.zfill(5)
    )


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    input_path = project_root / "data" / "raw" / "usgs_hourly_raw.csv"
    output_dir = project_root / "data" / "interim"
    output_path = output_dir / "usgs_hourly_clean.csv"

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, dtype={"site_id": str})

    # Basic cleanup
    df.columns = [c.strip() for c in df.columns]
    df["site_id"] = normalize_site_id(df["site_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["parameter_cd"] = normalize_parameter_cd(df["parameter_cd"])
    df["parameter_label"] = df["parameter_label"].astype(str).str.strip()

    print("Raw rows before filtering:", len(df))
    print("Unique parameter_cd values (sample):", sorted(df["parameter_cd"].dropna().unique())[:10])

    # Drop rows with critical missing values
    df = df.dropna(subset=["site_id", "timestamp", "parameter_cd", "value"])

    # Keep only stage/discharge parameters we care about
    df = df[df["parameter_cd"].isin(["00065", "00060"])].copy()

    print("Rows after parameter filter:", len(df))

    # Sort for stable processing
    df = df.sort_values(["site_id", "timestamp", "parameter_cd"]).reset_index(drop=True)

    # If duplicates exist at same site/timestamp/parameter, keep last non-null row
    df = df.drop_duplicates(
        subset=["site_id", "timestamp", "parameter_cd"],
        keep="last"
    )

    # Pivot to wide format: one row per site_id + timestamp
    wide = df.pivot_table(
        index=["site_id", "timestamp"],
        columns="parameter_cd",
        values="value",
        aggfunc="last"
    ).reset_index()

    # Rename columns to meaningful names
    wide = wide.rename(
        columns={
            "00065": "stage_now",
            "00060": "discharge_now",
        }
    )

    # Ensure columns exist even if one parameter is missing at some sites
    if "stage_now" not in wide.columns:
        wide["stage_now"] = pd.NA
    if "discharge_now" not in wide.columns:
        wide["discharge_now"] = pd.NA

    # Keep final order
    wide = wide[
        [
            "site_id",
            "timestamp",
            "stage_now",
            "discharge_now",
        ]
    ].sort_values(["site_id", "timestamp"]).reset_index(drop=True)

    wide.to_csv(output_path, index=False)

    print("✅ USGS hourly clean data saved successfully.")
    print(f"Saved to: {output_path}")
    print(f"Rows: {len(wide)}")
    print(f"Unique sites: {wide['site_id'].nunique()}")
    print("Missing stage_now:", int(wide["stage_now"].isna().sum()))
    print("Missing discharge_now:", int(wide["discharge_now"].isna().sum()))


if __name__ == "__main__":
    main()