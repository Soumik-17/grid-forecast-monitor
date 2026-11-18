"""Orchestrates weather fetch -> store (history backfill, incremental top-up, forecast snapshots)."""
from __future__ import annotations

import logging
from typing import Mapping

import pandas as pd

from .config import ARCHIVE_LAG_DAYS
from .pipeline import _utc, month_chunks
from .storage import ParquetStore
from .weather_client import WeatherClient

logger = logging.getLogger(__name__)

Locations = Mapping[str, tuple[float, float]]


def archive_end(now=None, lag_days: int = ARCHIVE_LAG_DAYS) -> pd.Timestamp:
    """Last hour we can reasonably ask the archive for (it lags real time)."""
    now = _utc(now) if now is not None else pd.Timestamp.now(tz="UTC")
    return now.normalize() - pd.Timedelta(days=lag_days) + pd.Timedelta(hours=23)


def _fetch_observed_range(client: WeatherClient, store: ParquetStore,
                          locations: Locations, start, end) -> dict:
    totals = {"requests": 0, "rows": 0, "null_values": 0}
    for chunk_start, chunk_end in month_chunks(start, end):
        for respondent, (lat, lon) in locations.items():
            df = client.fetch_observed(respondent, lat, lon, chunk_start, chunk_end)
            nulls = int(df.drop(columns=["period", "respondent"]).isna().sum().sum())
            store.upsert(df)
            logger.info("%s %s..%s rows=%d nulls=%d", respondent,
                        chunk_start.date(), chunk_end.date(), len(df), nulls)
            totals["requests"] += 1
            totals["rows"] += len(df)
            totals["null_values"] += nulls
    return totals


def run_weather_backfill(client, store, locations: Locations, start, end=None) -> dict:
    """Download observed weather history for every location. Safe to re-run."""
    return _fetch_observed_range(client, store, locations, start, end or archive_end())


def run_weather_incremental(client, store, locations: Locations,
                            lookback_hours: int = 72, end=None) -> dict:
    """Top up observed weather from the last stored hour (minus a lookback for revisions)."""
    latest = {r: store.latest_period(r) for r in locations}
    have = {r: p for r, p in latest.items() if p is not None}
    if not have:
        raise RuntimeError("No existing weather data. Run `weather-backfill` first.")
    missing = [r for r in locations if r not in have]
    if missing:
        logger.warning("No stored weather for %s; skipping. Run `weather-backfill` for these.", missing)
    start = min(have.values()) - pd.Timedelta(hours=lookback_hours)
    end = end if end is not None else archive_end()
    if _utc(start) > _utc(end):
        logger.info("Weather already up to date.")
        return {"requests": 0, "rows": 0, "null_values": 0}
    return _fetch_observed_range(client, store, {r: locations[r] for r in have}, start, end)


def run_weather_forecast(client, store, locations: Locations,
                         forecast_days: int = 3, issued_at=None) -> dict:
    """Snapshot the current forecast. Each snapshot is kept (keyed by `issued_at`), which
    builds a true 'forecast as it was known at the time' history for leakage-free training."""
    issued_at = _utc(issued_at) if issued_at is not None else pd.Timestamp.now(tz="UTC").floor("h")
    rows = 0
    for respondent, (lat, lon) in locations.items():
        df = client.fetch_forecast(respondent, lat, lon, forecast_days, issued_at)
        store.upsert(df)
        rows += len(df)
    logger.info("Stored %d forecast rows issued at %s", rows, issued_at)
    return {"locations": len(locations), "rows": rows}