from __future__ import annotations

import argparse
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..analytics.build import build_analytics, write_analytics
from ..ingestion.config import (BA_LOCATIONS, DEFAULT_DATA_DIR, DEFAULT_RESPONDENTS, DEFAULT_TYPES,
                                get_api_key)
from ..ingestion.eia_client import EIAClient
from ..ingestion.pipeline import run_backfill, run_incremental
from ..ingestion.storage import EIA_KEY, WEATHER_OBSERVED_KEY, ParquetStore
from ..ingestion.weather_client import WeatherClient
from ..ingestion.weather_pipeline import archive_end, run_weather_backfill, run_weather_incremental
from ..processing.curate import build_curated
from .publish import publish_bundle

logger = logging.getLogger(__name__)


class StaleDataError(RuntimeError):
    """Raised when a region's newest reading is older than allowed."""


@dataclass
class RefreshConfig:
    raw_dir: Path = Path(DEFAULT_DATA_DIR)
    curated_dir: Path = Path("data/curated")
    analytics_dir: Path = Path("data/analytics")
    published_dir: Path = Path("data/published")
    respondents: tuple = tuple(DEFAULT_RESPONDENTS)
    types: tuple = tuple(DEFAULT_TYPES)
    start: str = "2022-01-01"          # where a first-time backfill begins
    lookback_hours: int = 72           # re-pull this much recent history to pick up revisions
    publish_hourly_days: int = 60
    max_lag_hours: float = 48.0


def ingest(cfg: RefreshConfig, eia_client, weather_client, now: pd.Timestamp) -> dict:
    """Backfill any region with no data yet, top up the rest. Safe to re-run at any time."""
    eia_store = ParquetStore(cfg.raw_dir / "eia" / "region_data", EIA_KEY)
    wx_store = ParquetStore(cfg.raw_dir / "weather" / "observed", WEATHER_OBSERVED_KEY)
    hour = now.floor("h")
    out = {}

    new = [r for r in cfg.respondents if eia_store.latest_period(r) is None]
    old = [r for r in cfg.respondents if r not in new]
    if new:
        logger.info("EIA: first-time backfill from %s for %s", cfg.start, new)
        out["eia_backfill"] = run_backfill(eia_client, eia_store, new, cfg.types, cfg.start, end=hour)
    if old:
        out["eia_incremental"] = run_incremental(eia_client, eia_store, old, cfg.types, cfg.lookback_hours, end=hour)

    locations = {r: BA_LOCATIONS[r] for r in cfg.respondents}
    new_w = {r: v for r, v in locations.items() if wx_store.latest_period(r) is None}
    old_w = {r: v for r, v in locations.items() if r not in new_w}
    if new_w:
        logger.info("Weather: first-time backfill from %s for %s", cfg.start, list(new_w))
        out["weather_backfill"] = run_weather_backfill(weather_client, wx_store, new_w, cfg.start, end=archive_end(now))
    if old_w:
        out["weather_incremental"] = run_weather_incremental(weather_client, wx_store, old_w, cfg.lookback_hours,
                                                             end=archive_end(now))
    return out


def curate(cfg: RefreshConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    eia_raw = ParquetStore(cfg.raw_dir / "eia" / "region_data", EIA_KEY).read()
    wx_raw = ParquetStore(cfg.raw_dir / "weather" / "observed", WEATHER_OBSERVED_KEY).read()
    curated, quarantine = build_curated(eia_raw, wx_raw)
    cfg.curated_dir.mkdir(parents=True, exist_ok=True)
    curated.to_parquet(cfg.curated_dir / "hourly.parquet", index=False)
    for name, bad in quarantine.items():
        path = cfg.curated_dir / f"quarantine_{name}.parquet"
        if len(bad):
            bad.to_parquet(path, index=False)
        elif path.exists():
            path.unlink()                              # a clean run must not leave old rejects behind
    return curated, quarantine["eia"]


def write_summary(results: dict, path: str | Path | None) -> str:
    """Markdown status report; goes to the GitHub Actions run page when `path` is given."""
    league, quality = results["league"], results["data_quality"]
    latest = quality["latest_demand"].max()
    lines = [f"## Grid Forecast Monitor refresh",
             f"Data through **{latest:%Y-%m-%d %H:%M} UTC**. "
             f"{(league['status'] == 'ALERT').sum()} ALERT, {(league['status'] == 'WATCH').sum()} WATCH, "
             f"{(league['status'] == 'OK').sum()} OK.", "",
             "| Region | Status | Published error | Calibrated error | Bias | Why |", "|---|---|---|---|---|---|"]
    for r in league.itertuples():
        lines.append(f"| {r.respondent} | {r.status} | {100 * r.wape_raw:.1f}% | {100 * r.wape_hourly:.1f}% | "
                     f"{r.bias_raw_pct:+.1f}% | {r.reasons} |")
    text = "\n".join(lines) + "\n"
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)
    return text


def run(cfg: RefreshConfig | None = None, eia_client=None, weather_client=None,
        now: pd.Timestamp | None = None, skip_ingest: bool = False) -> dict:
    cfg = cfg or RefreshConfig()
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    steps: dict[str, float] = {}

    def timed(name, fn, *args, **kwargs):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        steps[name] = round(time.perf_counter() - t0, 1)
        logger.info("%-10s done in %.1fs", name, steps[name])
        return result

    ingested = {}
    if not skip_ingest:
        eia_client = eia_client or EIAClient(get_api_key())
        weather_client = weather_client or WeatherClient()
        ingested = timed("ingest", ingest, cfg, eia_client, weather_client, now)
    curated, quarantine = timed("curate", curate, cfg)
    results = timed("analytics", build_analytics, curated, quarantine, now)
    timed("write", write_analytics, results, cfg.analytics_dir)
    manifest = timed("publish", publish_bundle, cfg.analytics_dir, cfg.published_dir, cfg.publish_hourly_days, now)
    summary = write_summary(results, os.getenv("GITHUB_STEP_SUMMARY"))

    stale = results["data_quality"].query("lag_hours > @cfg.max_lag_hours")
    if len(stale):
        names = ", ".join(f"{r.respondent} ({r.lag_hours:.0f}h)" for r in stale.itertuples())
        raise StaleDataError(f"Data older than {cfg.max_lag_hours:.0f}h for: {names}")
    return {"ingest": ingested, "steps": steps, "manifest": manifest, "summary": summary, "results": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refresh data, analytics and the dashboard bundle")
    parser.add_argument("--skip-ingest", action="store_true", help="rebuild from raw data already on disk")
    parser.add_argument("--start", default="2022-01-01", help="where a first-time backfill begins")
    parser.add_argument("--max-lag-hours", type=float, default=48.0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = RefreshConfig(start=args.start, max_lag_hours=args.max_lag_hours)
    try:
        out = run(cfg, skip_ingest=args.skip_ingest)
    except StaleDataError as err:
        logger.error("STALE DATA: %s", err)
        return 1
    print(out["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())