from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from ..ingestion.config import BA_TIMEZONES
from ..ingestion.weather_client import HOURLY_VARIABLES

HORIZON = 48
BASE_TEMP_C = 18.0

DEMAND_FEATURES = ["lag_day","lag_week","y_origin","mean_24h","mean_168h"]
CALENDAR_FEATURES = ["hour","dayofweek","month","dayofyear","is_weekend","is_holiday"] 
WEATHER_FEATURES = [*HOURLY_VARIABLES, "heating_degree","cooling_degree","temp_mean_24h","temp_delta_24h"]

FEATURE_COLUMNS = ["horizon",*DEMAND_FEATURES,*CALENDAR_FEATURES,*WEATHER_FEATURES]

REFERENCE_COLUMNS = ["operator_forecast"]

def _roll(a: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    return pd.Series(a).rolling(window, min_periods=min_periods).mean().to_numpy()

def build_region_features(g: pd.DataFrame, respondent: str, horizon: int = HORIZON, origin_hour: int = 0,
                        origin_step_hours: int = 24, min_history_hours: int = 168) -> pd.DataFrame:
    idx, n = g.index, len(g)
    y = g["demand"].to_numpy(float)
    first = int(np.argmax(idx.hour == origin_hour))
    origins = np.arange(first, n - horizon, origin_step_hours)
    origins = origins[origins >= min_history_hours]
    if len(origins) == 0:
        return pd.DataFrame()

    h = np.arange(1, horizon + 1)
    target = origins[:, None] + h[None, :]

    day_lag = target - (24 * np.ceil(h/24).astype(int))[None, :]
    week_lag = target - 168
    t_pos = target.ravel()

    mean_24, mean_168 = _roll(y,24,12),_roll(y,168,84)
    temp = g["temperature_2m"].to_numpy(float)
    temp_24 = _roll(temp,24,12)

    tgt_idx = idx[t_pos]
    local = tgt_idx.tz_convert(BA_TIMEZONES.get(respondent, "UTC"))   # people live on local time
    local_dates = local.tz_localize(None).normalize()
    holidays = USFederalHolidayCalendar().holidays(start=local_dates.min(), end=local_dates.max())

    def per_origin(a: np.ndarray) -> np.ndarray:
        return np.repeat(a[origins], horizon)

    cols = {
        "respondent": respondent,
        "origin": idx[origins].repeat(horizon),
        "horizon": np.tile(h, len(origins)),
        "period": tgt_idx,
        "y": y[t_pos],
        "lag_day": y[day_lag.ravel()],
        "lag_week": y[week_lag.ravel()],
        "y_origin": per_origin(y),
        "mean_24h": per_origin(mean_24),
        "mean_168h": per_origin(mean_168),
        "hour": local.hour, "dayofweek": local.dayofweek,
        "month": local.month, "dayofyear": local.dayofyear,
        "is_weekend": np.asarray(local.dayofweek >= 5).astype(int),
        "is_holiday": np.asarray(local_dates.isin(holidays)).astype(int),
    }
    for var in HOURLY_VARIABLES:
        cols[var] = g[var].to_numpy(float)[t_pos]
    t = cols["temperature_2m"]
    cols["heating_degree"] = np.maximum(0, BASE_TEMP_C - t)
    cols["cooling_degree"] = np.maximum(0, t - BASE_TEMP_C)
    cols["temp_mean_24h"] = temp_24[t_pos]
    cols["temp_delta_24h"] = t - temp[(target - 24).ravel()]
    cols["operator_forecast"] = g["operator_forecast"].to_numpy(float)[t_pos]
    return pd.DataFrame(cols) 

def build_features(curated: pd.DataFrame, **kwargs) -> pd.DataFrame:
    parts = []
    for resp, g in curated.groupby("respondent"):
        parts.append(build_region_features(g.set_index("period").sort_index(), str(resp), **kwargs))
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    return df.dropna(subset=["y"]).reset_index(drop=True)     # can't learn from an unknown answer


def time_split(df: pd.DataFrame, test_days: int = 180, val_days: int = 90, horizon: int = HORIZON):
    """Chronological train / validation / test split by forecast origin, with a purge gap.

    A training row's answer lies up to `horizon` hours after its origin. Rows whose answers
    would land inside the next period are dropped, so no future information leaks backwards.
    """
    last_origin = df["origin"].max()
    test_start = last_origin - pd.Timedelta(days=test_days)
    val_start = test_start - pd.Timedelta(days=val_days)
    purge = pd.Timedelta(hours=horizon)
    train = df[df["origin"] <= val_start - purge]
    val = df[(df["origin"] > val_start) & (df["origin"] <= test_start - purge)]
    test = df[df["origin"] > test_start]
    return train, val, test


def run_features(curated_path: str = "data/curated/hourly.parquet",
                 out_path: str = "data/features/training.parquet") -> pd.DataFrame:
    df = build_features(pd.read_parquet(curated_path))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"Feature table: {len(df):,} rows x {df.shape[1]} columns, {df['respondent'].nunique()} regions")
    span_days = (df["origin"].max() - df["origin"].min()).days
    for name, part in zip(("train", "val", "test"), time_split(df)):
        if part.empty:
            print(f"  {name:5s}: {0:>9,} rows | (not enough history for this split)")
        else:
            print(f"  {name:5s}: {len(part):>9,} rows | origins {part['origin'].min():%Y-%m-%d} -> {part['origin'].max():%Y-%m-%d}")
    if span_days < 180 + 90 + 365:
        print(f"\nWARNING: only {span_days} days of forecast origins. The default split needs roughly "
              f"{180 + 90 + 365}+ days (180 test + 90 validation + at least a year to train). "
              "Check that `curate` was re-run after the full backfill.")
    missing = df[FEATURE_COLUMNS].isna().mean().sort_values(ascending=False)
    print("\nShare of missing values (top 6):\n", (missing.head(6) * 100).round(2).astype(str).add("%").to_string())
    return df


if __name__ == "__main__":
    run_features()