"""Command line entry point.

    python -m src.ingestion.cli backfill --start 2022-01-01          # EIA demand history
    python -m src.ingestion.cli incremental                          # EIA top-up
    python -m src.ingestion.cli weather-backfill --start 2022-01-01  # observed weather history
    python -m src.ingestion.cli weather-incremental                  # observed weather top-up
    python -m src.ingestion.cli weather-forecast                     # snapshot current forecast
    python -m src.ingestion.cli respondents                          # list valid EIA codes
"""
from __future__ import annotations

import pandas as pd
import argparse
import logging
from pathlib import Path

from .config import BA_LOCATIONS, DEFAULT_DATA_DIR, DEFAULT_RESPONDENTS, DEFAULT_TYPES, get_api_key
from .eia_client import EIAClient
from .pipeline import run_backfill, run_incremental
from .storage import EIA_KEY, WEATHER_FORECAST_KEY, WEATHER_OBSERVED_KEY, ParquetStore
from .weather_client import WeatherClient
from .weather_pipeline import run_weather_backfill, run_weather_forecast, run_weather_incremental

EIA_COMMANDS = {"respondents", "backfill", "incremental"}


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--respondents", nargs="+", default=list(DEFAULT_RESPONDENTS))
    common.add_argument("--types", nargs="+", default=list(DEFAULT_TYPES))
    common.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))

    parser = argparse.ArgumentParser(prog="ingest", description="Grid demand + weather ingestion")
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("backfill", parents=[common], help="EIA: download full history")
    b.add_argument("--start", required=True, help="UTC date, e.g. 2022-01-01")
    b.add_argument("--end", help="UTC date; defaults to now")
    i = sub.add_parser("incremental", parents=[common], help="EIA: top up recent data")
    i.add_argument("--lookback-hours", type=int, default=72)
    sub.add_parser("respondents", parents=[common], help="EIA: list valid respondent codes")

    wb = sub.add_parser("weather-backfill", parents=[common], help="weather: download observed history")
    wb.add_argument("--start", required=True)
    wb.add_argument("--end")
    wi = sub.add_parser("weather-incremental", parents=[common], help="weather: top up observed data")
    wi.add_argument("--lookback-hours", type=int, default=72)
    wf = sub.add_parser("weather-forecast", parents=[common], help="weather: snapshot current forecast")
    wf.add_argument("--forecast-days", type=int, default=3)
    return parser

def _end_of_day_if_date(value: str | None) -> pd.Timestamp | None:
    """`--end 2024-01-31` should include all of Jan 31, so a bare date means 23:00 that day."""
    if value is None:
        return None
    ts = pd.Timestamp(value)
    return ts + pd.Timedelta(hours=23) if len(value.strip()) <= 10 else ts


def _locations(respondents: list[str]) -> dict[str, tuple[float, float]]:
    unknown = [r for r in respondents if r not in BA_LOCATIONS]
    if unknown:
        raise SystemExit(f"No coordinates configured for {unknown}. Add them to BA_LOCATIONS in config.py.")
    return {r: BA_LOCATIONS[r] for r in respondents}


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger(__name__)
    data_dir = Path(args.data_dir)

    if args.command in EIA_COMMANDS:
        client = EIAClient(get_api_key())
        if args.command == "respondents":
            print(client.list_respondents().to_string(index=False))
            return
        store = ParquetStore(data_dir / "eia" / "region_data", EIA_KEY)
        if args.command == "backfill":
            summary = run_backfill(client, store, args.respondents, args.types, args.start, _end_of_day_if_date(args.end))
        else:
            summary = run_incremental(client, store, args.respondents, args.types, args.lookback_hours)
    else:
        client, locations = WeatherClient(), _locations(args.respondents)
        if args.command == "weather-forecast":
            store = ParquetStore(data_dir / "weather" / "forecast", WEATHER_FORECAST_KEY)
            summary = run_weather_forecast(client, store, locations, args.forecast_days)
        else:
            store = ParquetStore(data_dir / "weather" / "observed", WEATHER_OBSERVED_KEY)
            if args.command == "weather-backfill":
                summary = run_weather_backfill(client, store, locations, args.start, _end_of_day_if_date(args.end))
            else:
                summary = run_weather_incremental(client, store, locations, args.lookback_hours)
    log.info("Done: %s", summary)


if __name__ == "__main__":
    main()