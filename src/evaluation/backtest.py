"""Rolling-origin backtesting and the baseline forecasters.

A "forecaster" is any function (history, future) -> predictions, where
  history: rows up to and including the forecast origin (has `demand`)
  future:  the rows to predict, with `demand` and its flags REMOVED
so a model physically cannot peek at the answer.
"""
from __future__ import annotations

from typing import Callable, Mapping

import numpy as np
import pandas as pd

from .metrics import mase, seasonal_scale, wape

Forecaster = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]
LEAKY_COLUMNS = ["demand", "demand_missing", "demand_outlier", "demand_imputed"]


def seasonal_naive(m: int) -> Forecaster:
    """Predict the value from the same point in the previous cycle (m=24 daily, m=168 weekly).

    For horizon h we step back m * ceil(h / m) hours, the smallest whole number of cycles
    that lands at or before the origin, so it only ever uses data known at forecast time.
    """
    def forecast(history: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
        h = np.arange(1, len(future) + 1)
        lag = (m * np.ceil(h / m)).astype(int)
        source_times = future.index - pd.to_timedelta(lag, unit="h")
        return history["demand"].reindex(source_times).to_numpy(dtype=float)
    return forecast


def operator_forecast(history: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
    """The grid operator's own published day-ahead forecast (the industry baseline to beat)."""
    return future["operator_forecast"].to_numpy(dtype=float)


BASELINES: dict[str, Forecaster] = {
    "seasonal_naive_24h": seasonal_naive(24),
    "seasonal_naive_168h": seasonal_naive(168),
    "operator_day_ahead": operator_forecast,
}


def rolling_origin_backtest(curated: pd.DataFrame, forecasters: Mapping[str, Forecaster],
                            horizon: int = 48, test_days: int = 180, step_hours: int = 24) -> pd.DataFrame:
    """Walk forward through the last `test_days`, forecasting `horizon` hours from each origin.

    Returns a long table: model, respondent, origin, horizon, period, y, yhat.
    """
    out = []
    for resp, g in curated.groupby("respondent"):
        g = g.set_index("period").sort_index()
        last = g.index.max()
        first_origin = (last - pd.Timedelta(days=test_days)).ceil("D")
        origins = pd.date_range(first_origin, last - pd.Timedelta(hours=horizon), freq=f"{step_hours}h")
        for origin in origins:
            history = g.loc[:origin]
            window = g.loc[origin + pd.Timedelta(hours=1): origin + pd.Timedelta(hours=horizon)]
            if len(window) < horizon:
                continue
            future = window.drop(columns=LEAKY_COLUMNS)
            for name, fn in forecasters.items():
                yhat = np.asarray(fn(history, future), dtype=float)
                out.append(pd.DataFrame({
                    "model": name, "respondent": resp, "origin": origin,
                    "horizon": np.arange(1, horizon + 1), "period": window.index,
                    "y": window["demand"].to_numpy(), "yhat": yhat,
                }))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def score(results: pd.DataFrame, curated: pd.DataFrame, m: int = 168) -> pd.DataFrame:
    """WAPE and MASE per model and respondent (MASE scale comes from data before the test window)."""
    rows = []
    for (model, resp), g in results.groupby(["model", "respondent"]):
        train = curated[(curated["respondent"] == resp) & (curated["period"] <= g["origin"].min())]
        scale = seasonal_scale(train.sort_values("period")["demand"], m)
        rows.append({"model": model, "respondent": resp, "wape": wape(g["y"], g["yhat"]),
                     "mase": mase(g["y"], g["yhat"], scale),
                     "scored_points": int((g["y"].notna() & g["yhat"].notna()).sum())})
    return pd.DataFrame(rows)


def score_by_horizon(results: pd.DataFrame, bucket_hours: int = 24) -> pd.DataFrame:
    """WAPE per model per horizon bucket (1-24h, 25-48h, ...). Accuracy should degrade with horizon."""
    r = results.assign(bucket=((results["horizon"] - 1) // bucket_hours) * bucket_hours + 1)
    return (r.groupby(["model", "bucket"])
              .apply(lambda g: wape(g["y"], g["yhat"]), include_groups=False)
              .rename("wape").reset_index())


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    """Average across respondents, ranked best first."""
    return scores.groupby("model")[["wape", "mase"]].mean().sort_values("wape").round(4)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Score baseline forecasters on the curated data")
    parser.add_argument("--curated", default="data/curated/hourly.parquet")
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--test-days", type=int, default=180)
    args = parser.parse_args()

    curated = pd.read_parquet(args.curated)
    results = rolling_origin_backtest(curated, BASELINES, args.horizon, args.test_days)
    scores = score(results, curated)
    Path("reports").mkdir(exist_ok=True)
    scores.to_csv("reports/baseline_scores.csv", index=False)
    print("\nAverage across respondents:\n", summarize(scores).to_string())
    print("\nBy horizon bucket:\n", score_by_horizon(results).to_string(index=False))