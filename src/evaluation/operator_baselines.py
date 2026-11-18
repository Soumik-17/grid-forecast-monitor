from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..features.build import WEATHER_FEATURES
from ..models.lgbm import default_folds, make_fold
from .metrics import wape

def add_operator_ratio(features: pd.DataFrame, curated: pd.DataFrame, window: int = 168,
                       days: int = 7) -> pd.DataFrame:
    """Adds `operator_ratio` (overall, ending at the origin) and `hour_ratio` (same hour of day)."""
    parts = []
    for resp, g in curated.groupby("respondent"):
        g = g.set_index("period").sort_index()
        both = g["demand"].notna() & g["operator_forecast"].notna()
        num = g["demand"].where(both).rolling(window, min_periods=window // 2).sum()
        den = g["operator_forecast"].where(both).rolling(window, min_periods=window // 2).sum()
        r = (g["demand"] / g["operator_forecast"]).where(both)
        same_hour = pd.concat([r.shift(24 * j) for j in range(days)], axis=1)     # this hour, 1 day ago, 2 days ago...
        hour_ratio = same_hour.mean(axis=1).where(same_hour.notna().sum(axis=1) >= 3)
        parts.append(pd.DataFrame({"respondent": str(resp), "key": g.index,
                                   "operator_ratio": (num / den).to_numpy(), "hour_ratio": hour_ratio.to_numpy()}))
    ratios = pd.concat(parts, ignore_index=True)

    out = features.merge(ratios[["respondent", "key", "operator_ratio"]].rename(columns={"key": "origin"}),
                         on=["respondent", "origin"], how="left")
    # Same-hour ratio from whole days back, stepping back until it lands at or before the origin.
    lag_hours = 24 * np.ceil(out["horizon"] / 24).astype(int)
    out["hour_key"] = out["period"] - pd.to_timedelta(lag_hours, unit="h")
    out = out.merge(ratios[["respondent", "key", "hour_ratio"]].rename(columns={"key": "hour_key"}),
                    on=["respondent", "hour_key"], how="left")
    return out.drop(columns="hour_key")


def score_operator(test_df: pd.DataFrame, curated: pd.DataFrame) -> pd.DataFrame:
    """Per-region WAPE of the raw and the two corrected operator forecasts (identical rows)."""
    d = add_operator_ratio(test_df, curated)
    d["operator_corrected"] = d["operator_forecast"] * d["operator_ratio"]
    d["operator_hourly"] = d["operator_forecast"] * d["hour_ratio"]
    models = ["operator_forecast", "operator_corrected", "operator_hourly"]
    d = d[d[["y", *models, *WEATHER_FEATURES]].notna().all(axis=1)]
    rows = [{"respondent": str(resp), "operator_raw": wape(g["y"], g["operator_forecast"]),
             "operator_corrected": wape(g["y"], g["operator_corrected"]),
             "operator_hourly": wape(g["y"], g["operator_hourly"]),
             "operator_bias_pct": 100 * (g["operator_forecast"].sum() / g["y"].sum() - 1)}
            for resp, g in d.groupby("respondent")]
    return pd.DataFrame(rows).set_index("respondent")


def main(features_path: str, curated_path: str, reports_dir: str = "reports") -> None:
    features, curated = pd.read_parquet(features_path), pd.read_parquet(curated_path)
    for name, (start, end) in default_folds(features).items():
        _, _, test = make_fold(features, start, end)
        table = score_operator(test, curated)
        lgbm_csv = Path(reports_dir) / f"lgbm_scores_{name}.csv"
        if lgbm_csv.exists():           # add the LightGBM column if that fold has been trained
            lg = pd.read_csv(lgbm_csv)
            table.insert(0, "lightgbm", lg[lg["model"] == "lightgbm"].set_index("respondent")["wape"])
        table.loc["AVERAGE"] = table.mean()
        print(f"\n===== fold: {name} | WAPE by region (bias in %, operator forecast vs actual) =====")
        print(table.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score raw vs bias-corrected operator forecasts")
    parser.add_argument("--features", default="data/features/training.parquet")
    parser.add_argument("--curated", default="data/curated/hourly.parquet")
    args = parser.parse_args()
    main(args.features, args.curated)