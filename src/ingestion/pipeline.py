"""Orchestrates fetch -> store for backfills and incremental updates."""
from __future__ import annotations

import logging
from typing import Iterator, Sequence

import pandas as pd

from .eia_client import EIAClient
from .storage import ParquetStore

logger = logging.getLogger(__name__)


def _utc(ts: pd.Timestamp | str) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def month_chunks(start, end) -> Iterator[tuple[pd.Timestamp, pd.Timestamp]]:
    """Split [start, end] into calendar-month windows (hour-granular, inclusive)."""
    cur, end = _utc(start), _utc(end)
    while cur <= end:
        next_month = cur.normalize().replace(day=1) + pd.offsets.MonthBegin(1)
        yield cur, min(end, next_month - pd.Timedelta(hours=1))
        cur = next_month


def _ingest_range(client: EIAClient, store: ParquetStore, respondents: Sequence[str],
                  types: Sequence[str], start, end) -> dict:
    totals = {"chunks": 0, "rows": 0, "null_values": 0, "partitions": 0}
    for chunk_start, chunk_end in month_chunks(start, end):
        df = client.fetch_region_data(respondents, types, chunk_start, chunk_end)
        nulls = int(df["value"].isna().sum())
        written = store.upsert(df)
        logger.info("%s -> %s | rows=%d null_values=%d partitions=%d",
                    chunk_start.strftime("%Y-%m-%dT%H"), chunk_end.strftime("%Y-%m-%dT%H"),
                    len(df), nulls, written)
        totals["chunks"] += 1
        totals["rows"] += len(df)
        totals["null_values"] += nulls
        totals["partitions"] += written
    return totals


def run_backfill(client, store, respondents, types, start, end=None) -> dict:
    """Pull full history month by month. Safe to re-run: upserts are idempotent."""
    end = end or pd.Timestamp.now(tz="UTC").floor("h")
    return _ingest_range(client, store, respondents, types, start, end)


def run_incremental(client, store, respondents, types, lookback_hours: int = 72, end=None) -> dict:
    """Top up from the last stored hour, re-pulling a lookback window to catch revisions."""
    latest = {r: store.latest_period(r) for r in respondents}
    have = {r: p for r, p in latest.items() if p is not None}
    if not have:
        raise RuntimeError("No existing data found. Run `backfill` first.")
    missing = [r for r in respondents if r not in have]
    if missing:
        logger.warning("No stored data for %s; skipping them. Run `backfill` for these.", missing)
    start = min(have.values()) - pd.Timedelta(hours=lookback_hours)
    end = end or pd.Timestamp.now(tz="UTC").floor("h")
    logger.info("Incremental from %s (lookback=%dh) for %d respondents", start, lookback_hours, len(have))
    return _ingest_range(client, store, list(have), types, start, end)