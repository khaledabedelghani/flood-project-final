from pathlib import Path
import pandas as pd


def normalize_site_id(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(".0", "", regex=False)
        .str.zfill(8)
    )


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    input_path = project_root / "data" / "raw" / "usgs_hourly_raw.csv"
    output_dir = project_root / "data" / "results"
    output_path = output_dir / "usgs_raw_cadence_audit_v1.csv"

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, dtype={"site_id": str})
    df["site_id"] = normalize_site_id(df["site_id"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    # منكتفي stage لحتى ما نكرر timestamps من parameterين
    if "parameter_cd" in df.columns:
        df["parameter_cd"] = (
            df["parameter_cd"]
            .astype(str)
            .str.strip()
            .str.replace(".0", "", regex=False)
            .str.zfill(5)
        )
        df = df[df["parameter_cd"] == "00065"].copy()

    df = df.dropna(subset=["site_id", "timestamp"]).copy()
    df = df.sort_values(["site_id", "timestamp"]).drop_duplicates(
        subset=["site_id", "timestamp"],
        keep="last"
    )

    rows = []

    for site_id, site_df in df.groupby("site_id"):
        site_df = site_df.sort_values("timestamp").copy()
        deltas = site_df["timestamp"].diff().dropna()

        if deltas.empty:
            rows.append({
                "site_id": site_id,
                "rows": len(site_df),
                "median_delta_minutes": None,
                "mode_delta_minutes": None,
                "top_3_common_deltas_minutes": None,
                "min_delta_minutes": None,
                "max_delta_minutes": None,
                "n_unique_deltas": 0,
                "cadence_type": "insufficient_data",
            })
            continue

        delta_minutes = deltas.dt.total_seconds() / 60.0
        delta_minutes = delta_minutes.round(3)

        mode_delta = delta_minutes.mode()
        mode_delta_value = float(mode_delta.iloc[0]) if not mode_delta.empty else None

        counts = delta_minutes.value_counts().head(3)
        top_3 = "; ".join([f"{idx}min ({val})" for idx, val in counts.items()])

        n_unique = int(delta_minutes.nunique())

        if n_unique == 1:
            cadence_type = "regular"
        elif n_unique <= 3:
            cadence_type = "mostly_regular"
        else:
            cadence_type = "mixed"

        rows.append({
            "site_id": site_id,
            "rows": len(site_df),
            "median_delta_minutes": float(delta_minutes.median()),
            "mode_delta_minutes": mode_delta_value,
            "top_3_common_deltas_minutes": top_3,
            "min_delta_minutes": float(delta_minutes.min()),
            "max_delta_minutes": float(delta_minutes.max()),
            "n_unique_deltas": n_unique,
            "cadence_type": cadence_type,
        })

    out = pd.DataFrame(rows).sort_values("site_id").reset_index(drop=True)
    out.to_csv(output_path, index=False)

    print("✅ USGS raw cadence audit completed.")
    print(f"Saved to: {output_path}")
    print("\nCadence summary:")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()