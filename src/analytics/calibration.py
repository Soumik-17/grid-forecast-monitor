from __future__ import annotations

import pandas as pd


def add_calibrated_forecasts(curated: pd.DataFrame, days: int = 7, window: int = 168,
                             lag_hours: int = 24) -> pd.DataFrame:
    """Adds `forecast_scaled` and `forecast_hourly`. Needs each region's complete hourly grid."""
    parts = []
    for _, g in curated.groupby("respondent", sort=False):
        g = g.sort_values("period").set_index("period")
        both = g["demand"].notna() & g["operator_forecast"].notna()
        demand, forecast = g["demand"].where(both), g["operator_forecast"].where(both)

        num = demand.rolling(window, min_periods=window // 2).sum().shift(lag_hours)
        den = forecast.rolling(window, min_periods=window // 2).sum().shift(lag_hours)

        ratio = demand / forecast
        same_hour = pd.concat([ratio.shift(lag_hours + 24 * j) for j in range(days)], axis=1)
        hour_ratio = same_hour.mean(axis=1).where(same_hour.notna().sum(axis=1) >= 3)

        parts.append(g.assign(forecast_scaled=g["operator_forecast"] * (num / den),
                              forecast_hourly=g["operator_forecast"] * hour_ratio).reset_index())
    return pd.concat(parts, ignore_index=True)