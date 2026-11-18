"""Central place for ingestion settings, so nothing is hard-coded in the logic."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Balancing authorities (EIA "respondent" codes). Verify against the API with:
#   python -m src.ingestion.cli respondents
DEFAULT_RESPONDENTS: tuple[str, ...] = (
    "CISO", "ERCO", "PJM", "MISO", "NYIS", "ISNE",
    "SWPP", "BPAT", "TVA", "FPL", "DUK", "SOCO",
)

# D = actual demand, DF = the operator's own day-ahead demand forecast (our baseline to beat).
DEFAULT_TYPES: tuple[str, ...] = ("D", "DF")

# One representative (lat, lon) per balancing authority, used to fetch weather.
# These are proxies (a large city in each region). A stronger version averages
# several population-weighted points per region.
BA_LOCATIONS: dict[str, tuple[float, float]] = {
    "CISO": (34.05, -118.24),   # Los Angeles
    "ERCO": (32.78, -96.80),    # Dallas
    "PJM":  (39.95, -75.17),    # Philadelphia
    "MISO": (41.88, -87.63),    # Chicago
    "NYIS": (40.71, -74.01),    # New York City
    "ISNE": (42.36, -71.06),    # Boston
    "SWPP": (35.47, -97.52),    # Oklahoma City
    "BPAT": (45.52, -122.68),   # Portland
    "TVA":  (36.16, -86.78),    # Nashville
    "FPL":  (25.76, -80.19),    # Miami
    "DUK":  (35.23, -80.84),    # Charlotte
    "SOCO": (33.75, -84.39),    # Atlanta
}

# The weather archive lags real time by several days; we never ask beyond this.
ARCHIVE_LAG_DAYS = 5

BA_TIMEZONES: dict[str, str] = {
    "CISO": "America/Los_Angeles", "ERCO": "America/Chicago", "PJM": "America/New_York",
    "MISO": "America/Chicago", "NYIS": "America/New_York", "ISNE": "America/New_York",
    "SWPP": "America/Chicago", "BPAT": "America/Los_Angeles", "TVA": "America/Chicago",
    "FPL": "America/New_York", "DUK": "America/New_York", "SOCO": "America/New_York",
}

DEFAULT_DATA_DIR = Path(os.getenv("DATA_DIR", "data/raw"))


def get_api_key() -> str:
    key = os.getenv("EIA_API_KEY", "").strip()
    if not key:
        raise RuntimeError("EIA_API_KEY is not set. Copy .env.example to .env and add your key.")
    return key