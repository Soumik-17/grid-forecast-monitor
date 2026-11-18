from __future__ import annotations

from pathlib import Path

import pandas as pd

from .accuracy import (MODELS, daily_accuracy, hourly_bias_profile, peak_accuracy, rolling_accuracy,
                       shape_gap)
from .calibration import add_calibrated_forecasts
from .drift import Thresholds, detect_level_shifts, status_table


def data_quality_table(curated: pd.DataFrame, quarantine: pd.DataFrame | None = None,
                       now: pd.Timestamp | None = None) -> pd.DataFrame:
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    rows = []
    for resp, g in curated.groupby("respondent"):
        latest = g.loc[g["demand"].notna(), "period"].max()
        gone = g["demand"].isna()
        run = (gone != gone.shift()).cumsum()
        rows.append({"respondent": str(resp), "hours": len(g),
                     "missing_demand_pct": 100 * gone.mean(),
                     "missing_forecast_pct": 100 * g["operator_forecast"].isna().mean(),
                     "longest_gap_hours": int(gone.groupby(run).sum().max()),
                     "outlier_hours": int(g["demand_outlier"].sum()),
                     "imputed_hours": int(g["demand_imputed"].sum()),
                     "latest_demand": latest, "lag_hours": (now - latest).total_seconds() / 3600})
    table = pd.DataFrame(rows)
    counts = (quarantine.assign(respondent=quarantine["respondent"].astype(str)).groupby("respondent").size()
              if quarantine is not None and len(quarantine) else pd.Series(dtype=int))
    table["quarantined_rows"] = table["respondent"].map(counts).fillna(0).astype(int)
    return table


def league_table(daily: pd.DataFrame, peaks: pd.DataFrame, status: pd.DataFrame,
                 quality: pd.DataFrame, days: int = 90) -> pd.DataFrame:
    """One row per region: recent accuracy of each forecast version, status, peak accuracy, data health."""
    recent = daily[daily["date"] > daily["date"].max() - pd.Timedelta(days=days)]
    sums = recent.groupby(["respondent", "model"])[["abs_err", "err", "demand"]].sum()
    wape = (sums["abs_err"] / sums["demand"]).unstack("model").add_prefix("wape_")
    wape["bias_raw_pct"] = 100 * sums.xs("raw", level="model")["err"] / sums.xs("raw", level="model")["demand"]
    wape["gain_hourly_pct"] = 100 * (wape["wape_raw"] - wape["wape_hourly"]) / wape["wape_raw"]
    table = (wape.reset_index()
             .merge(status[["respondent", "status", "reasons", "shape_gap_pp"]], on="respondent", how="left")
             .merge(peaks[["respondent", "peak_wape_raw", "peak_wape_hourly"]], on="respondent", how="left")
             .merge(quality[["respondent", "missing_demand_pct", "lag_hours"]], on="respondent", how="left"))
    order = {"ALERT": 0, "WATCH": 1, "OK": 2}
    return table.sort_values(["status", "wape_raw"], key=lambda s: s.map(order) if s.name == "status" else -s
                             ).reset_index(drop=True)


def build_analytics(curated: pd.DataFrame, quarantine: pd.DataFrame | None = None,
                    now: pd.Timestamp | None = None, thresholds: Thresholds = Thresholds()) -> dict:
    cal = add_calibrated_forecasts(curated)
    daily = daily_accuracy(cal)
    rolling = rolling_accuracy(daily)
    raw_daily = daily[daily["model"] == "raw"]
    shifts = []
    for resp, g in raw_daily.groupby("respondent"):
        found = detect_level_shifts((100 * g["err"] / g["demand"]).set_axis(g["date"]))
        shifts.append(found.assign(respondent=resp))
    gaps = shape_gap(cal)
    status = status_table(rolling, gaps, thresholds)
    quality = data_quality_table(curated, quarantine, now)
    peaks = peak_accuracy(cal)
    non_empty = [s for s in shifts if len(s)]
    level_shifts = (pd.concat(non_empty, ignore_index=True) if non_empty
                    else pd.DataFrame(columns=["date", "step_pp", "before_pp", "after_pp", "respondent"]))
    return {"hourly_forecasts": cal[["period", "respondent", "demand", "operator_forecast",
                                     "forecast_scaled", "forecast_hourly"]],
            "daily_accuracy": daily, "rolling_accuracy": rolling,
            "hourly_bias": hourly_bias_profile(cal), "peak_accuracy": peaks,
            "level_shifts": level_shifts, "status": status,
            "data_quality": quality, "league": league_table(daily, peaks, status, quality)}


def write_analytics(results: dict, out_dir: str | Path = "data/analytics") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_parquet(out / f"{name}.parquet", index=False)


if __name__ == "__main__":
    curated = pd.read_parquet("data/curated/hourly.parquet")
    q_path = Path("data/curated/quarantine_eia.parquet")
    results = build_analytics(curated, pd.read_parquet(q_path) if q_path.exists() else None)
    write_analytics(results)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\nLEAGUE TABLE (last 90 days; WAPE as a fraction, bias in %)\n",
          results["league"].round(3).to_string(index=False))
    print("\nDETECTED LEVEL SHIFTS\n", results["level_shifts"].round(2).to_string(index=False)
          if len(results["level_shifts"]) else "none")