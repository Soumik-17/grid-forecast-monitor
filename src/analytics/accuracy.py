from __future__ import annotations

import pandas as pd

from ..ingestion.config import BA_TIMEZONES

MODELS = {"raw": "operator_forecast", "scaled": "forecast_scaled", "hourly": "forecast_hourly"}


def eligible(cal: pd.DataFrame) -> pd.DataFrame:
    return cal[cal["demand"].notna() & cal[list(MODELS.values())].notna().all(axis=1)]


def daily_accuracy(cal: pd.DataFrame) -> pd.DataFrame:
    """One row per region, UTC day and model: summed absolute error, signed error, demand."""
    d = eligible(cal)
    day = d["period"].dt.floor("D")
    frames = []
    for model, col in MODELS.items():
        err = d[col] - d["demand"]
        frames.append(pd.DataFrame({"respondent": d["respondent"].astype(str), "date": day, "model": model,
                                    "abs_err": err.abs(), "err": err, "demand": d["demand"]}))
    return (pd.concat(frames).groupby(["respondent", "date", "model"], as_index=False)
            .agg(abs_err=("abs_err", "sum"), err=("err", "sum"), demand=("demand", "sum"), hours=("demand", "size")))


def rolling_accuracy(daily: pd.DataFrame, window_days: int = 28) -> pd.DataFrame:
    """Rolling WAPE and bias over a calendar window (needs at least half the days)."""
    out = []
    for (resp, model), g in daily.groupby(["respondent", "model"]):
        r = (g.set_index("date").sort_index()[["abs_err", "err", "demand"]]
             .rolling(f"{window_days}D", min_periods=window_days // 2).sum())
        out.append(pd.DataFrame({"respondent": resp, "model": model, "date": r.index,
                                 "wape": (r["abs_err"] / r["demand"]).to_numpy(),
                                 "bias_pct": (100 * r["err"] / r["demand"]).to_numpy()}))
    return pd.concat(out, ignore_index=True)


def hourly_bias_profile(cal: pd.DataFrame, by: str = "Q") -> pd.DataFrame:
    """Bias of the raw forecast by LOCAL hour of day and quarter: the data behind the heatmap."""
    d = cal[cal["demand"].notna() & cal["operator_forecast"].notna()]
    frames = []
    for resp, g in d.groupby("respondent"):
        local = g["period"].dt.tz_convert(BA_TIMEZONES.get(str(resp), "UTC"))
        frames.append(pd.DataFrame({"respondent": str(resp),
                                    "quarter": local.dt.tz_localize(None).dt.to_period(by).astype(str),
                                    "local_hour": local.dt.hour, "demand": g["demand"],
                                    "forecast": g["operator_forecast"]}))
    t = pd.concat(frames).groupby(["respondent", "quarter", "local_hour"], as_index=False).agg(
        demand=("demand", "sum"), forecast=("forecast", "sum"), hours=("demand", "size"))
    t["bias_pct"] = 100 * (t["forecast"] / t["demand"] - 1)
    return t[["respondent", "quarter", "local_hour", "bias_pct", "hours"]]


def shape_gap(cal: pd.DataFrame, days: int = 90) -> pd.Series:
    """Spread (best minus worst local hour) of the raw forecast's bias over the last `days` days.

    A large spread means the forecast is off in some hours of the day and fine in others,
    which a single overall scale factor cannot fix (e.g. a solar-shaped gap at midday)."""
    d = cal[cal["demand"].notna() & cal["operator_forecast"].notna()]
    d = d[d["period"] > d["period"].max() - pd.Timedelta(days=days)]
    out = {}
    for resp, g in d.groupby("respondent"):
        hour = g["period"].dt.tz_convert(BA_TIMEZONES.get(str(resp), "UTC")).dt.hour
        by_hour = g.groupby(hour.to_numpy())[["demand", "operator_forecast"]].sum()
        bias = 100 * (by_hour["operator_forecast"] / by_hour["demand"] - 1)
        out[str(resp)] = float(bias.max() - bias.min())
    return pd.Series(out, name="shape_gap_pp")


def peak_accuracy(cal: pd.DataFrame, quantile: float = 0.95, days: int = 365) -> pd.DataFrame:
    """Accuracy on each region's highest-demand hours (top 5% by default), where errors cost most."""
    d = eligible(cal)
    d = d[d["period"] > d["period"].max() - pd.Timedelta(days=days)]
    rows = []
    for resp, g in d.groupby("respondent"):
        p = g[g["demand"] >= g["demand"].quantile(quantile)]
        row = {"respondent": str(resp), "peak_hours": len(p)}
        for model, col in MODELS.items():
            row[f"peak_wape_{model}"] = float((p[col] - p["demand"]).abs().sum() / p["demand"].sum())
        row["peak_bias_raw_pct"] = float(100 * (p["operator_forecast"].sum() / p["demand"].sum() - 1))
        rows.append(row)
    return pd.DataFrame(rows)