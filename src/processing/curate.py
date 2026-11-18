"""Raw -> curated. Validates, quarantines bad rows, builds one hourly table per region.

The raw layer is never modified. Every cleaning decision here is recorded as a flag
column, so you can always see (and change) what was done to the data.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from ..ingestion.config import DEFAULT_DATA_DIR
from ..ingestion.storage import EIA_KEY, WEATHER_OBSERVED_KEY, ParquetStore
from ..ingestion.weather_client import HOURLY_VARIABLES
from ..validation.quality import completeness, staleness, validate_and_quarantine
from ..validation.schemas import eia_schema, weather_schema

logger = logging.getLogger(__name__)

DEMAND_FLAGS = ["demand_missing", "demand_outlier", "demand_imputed"]


def fill_short_gaps(s: pd.Series, max_gap: int) -> pd.Series:
    """Linearly interpolate runs of NaN no longer than `max_gap`; leave longer runs empty.

    (pandas' own `limit=` would fill the *start* of a long gap, which we don't want.)
    """
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    interpolated = s.interpolate(method="time", limit_area="inside")
    return s.where(~(isna & (run_len <= max_gap)), interpolated)


def clean_demand(demand: pd.Series, max_gap_hours: int = 3, outlier_tol: float = 0.5,
                 reference: pd.Series | None = None, corroboration_tol: float = 0.25,
                 no_reference_tol: float = 1.0) -> pd.DataFrame:
    """Flag outliers, then fill short gaps. `demand` must have a complete hourly UTC index.

    A value is an outlier if it sits more than `outlier_tol` away from the centered one-week
    rolling median AND an independent `reference` (the operator's own forecast) doesn't agree
    with it. If the operator also expected that level, it is a real event, not a data error.
    Where the reference is missing there is nothing to cross-check against, so only extreme
    deviations (more than `no_reference_tol`, i.e. 100%) are flagged.
    """
    missing = demand.isna()
    rolling_median = demand.rolling(168, center=True, min_periods=24).median()
    deviation = ((demand / rolling_median) - 1).abs()
    if reference is None:
        outlier = deviation > outlier_tol
    else:
        has_reference = reference.notna()
        corroborated = ((demand / reference) - 1).abs() <= corroboration_tol
        outlier = ((has_reference & (deviation > outlier_tol) & ~corroborated)
                   | (~has_reference & (deviation > no_reference_tol)))
    cleaned = demand.mask(outlier)
    filled = fill_short_gaps(cleaned, max_gap_hours)
    return pd.DataFrame({
        "demand": filled,
        "demand_missing": missing,
        "demand_outlier": outlier,
        "demand_imputed": cleaned.isna() & filled.notna(),
    })


def build_curated(eia_raw: pd.DataFrame, weather_raw: pd.DataFrame,
                  max_gap_hours: int = 3, outlier_tol: float = 0.5):
    """Returns (curated, quarantine) where quarantine = {"eia": df, "weather": df}."""
    eia, eia_bad = validate_and_quarantine(eia_raw, eia_schema(), "eia")
    wx, wx_bad = validate_and_quarantine(weather_raw, weather_schema(), "weather")

    wide = (eia.pivot(index=["respondent", "period"], columns="type", values="value")
               .reindex(columns=["D", "DF"])
               .rename(columns={"D": "demand", "DF": "operator_forecast"})
               .reset_index())
    wide.columns.name = None
    wx = wx.drop(columns=["ingested_at"])

    frames = []
    for resp, g in wide.groupby("respondent"):
        g = g.set_index("period").sort_index()
        grid = pd.date_range(g.index.min(), g.index.max(), freq="h")   # complete hourly index
        g = g.reindex(grid).rename_axis("period")
        g["respondent"] = resp

        w = wx[wx["respondent"] == resp].set_index("period").sort_index().drop(columns=["respondent"])
        g = g.join(w[list(HOURLY_VARIABLES)], how="left")
        for var in HOURLY_VARIABLES:                                    # weather is smooth: fill short gaps
            g[var] = fill_short_gaps(g[var], max_gap_hours)

        flags = clean_demand(g["demand"], max_gap_hours, outlier_tol, reference=g["operator_forecast"])
        g = g.drop(columns=["demand"]).join(flags)
        frames.append(g.reset_index())

    curated = pd.concat(frames, ignore_index=True)
    curated["respondent"] = curated["respondent"].astype("string")
    cols = ["period", "respondent", "demand", "operator_forecast", *DEMAND_FLAGS, *HOURLY_VARIABLES]
    return curated[cols], {"eia": eia_bad, "weather": wx_bad}


def run_curate(data_dir: str | Path = DEFAULT_DATA_DIR, out_dir: str | Path = "data/curated") -> pd.DataFrame:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    eia_raw = ParquetStore(data_dir / "eia" / "region_data", EIA_KEY).read()
    wx_raw = ParquetStore(data_dir / "weather" / "observed", WEATHER_OBSERVED_KEY).read()

    curated, quarantine = build_curated(eia_raw, wx_raw)

    out_dir.mkdir(parents=True, exist_ok=True)
    curated.to_parquet(out_dir / "hourly.parquet", index=False)
    for name, bad in quarantine.items():
        if len(bad):
            bad.to_parquet(out_dir / f"quarantine_{name}.parquet", index=False)

    print("\nCompleteness (raw EIA):\n", completeness(eia_raw).to_string(index=False))
    print("\nStaleness:\n", staleness(eia_raw).to_string(index=False))
    print(f"\nCurated rows: {len(curated):,} | outliers flagged: {int(curated['demand_outlier'].sum()):,} "
          f"| imputed hours: {int(curated['demand_imputed'].sum()):,} "
          f"| still-missing demand hours: {int(curated['demand'].isna().sum()):,}")
    return curated


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run_curate()