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

    input_path = project_root / "data" / "interim" / "aligned_hourly_weather_base.csv"
    output_path = project_root / "data" / "interim" / "aligned_with_target.csv"

    inp = pd.read_csv(input_path, dtype={"site_id": str})
    out = pd.read_csv(output_path, dtype={"site_id": str})

    inp["site_id"] = normalize_site_id(inp["site_id"])
    out["site_id"] = normalize_site_id(out["site_id"])

    inp["timestamp"] = pd.to_datetime(inp["timestamp"], errors="coerce", utc=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce", utc=True)

    print("INPUT rows:", len(inp))
    print("OUTPUT rows:", len(out))
    print("INPUT unique sites:", inp["site_id"].nunique())
    print("OUTPUT unique sites:", out["site_id"].nunique())

    print("\nMissing in input:")
    print("timestamp:", int(inp["timestamp"].isna().sum()))
    print("target_threshold_ft:", int(pd.to_numeric(inp["target_threshold_ft"], errors="coerce").isna().sum()))
    print("stage_now:", int(pd.to_numeric(inp["stage_now"], errors="coerce").isna().sum()))

    inp_counts = inp.groupby("site_id").size().rename("input_rows")
    out_counts = out.groupby("site_id").size().rename("output_rows")

    compare = pd.concat([inp_counts, out_counts], axis=1).fillna(0)
    compare["lost_rows"] = compare["input_rows"] - compare["output_rows"]

    print("\nPer-site comparison:")
    print(compare.to_string())


if __name__ == "__main__":
    main()