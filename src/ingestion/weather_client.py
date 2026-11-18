"""Client for the Open-Meteo weather APIs (free, no API key needed).

Two endpoints, two different jobs:
  * archive  -> what the weather actually was (training data)
  * forecast -> what the weather is predicted to be (what we'll have at inference time)
"""
from __future__ import annotations

import logging
import time
from typing import Sequence

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_VARIABLES = (
    "temperature_2m", "apparent_temperature", "relative_humidity_2m",
    "wind_speed_10m", "cloud_cover", "shortwave_radiation",
)
TIME_FORMAT = "%Y-%m-%dT%H:%M"


class WeatherError(RuntimeError):
    """Raised when Open-Meteo fails or returns something unusable."""


def _date(ts: pd.Timestamp | str) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


class WeatherClient:
    def __init__(self, session: requests.Session | None = None,
                 variables: Sequence[str] = HOURLY_VARIABLES,
                 pause_seconds: float = 0.3, timeout: int = 60):
        self.variables = tuple(variables)
        self.pause_seconds = pause_seconds
        self.timeout = timeout
        self.session = session or self._build_session()

    @staticmethod
    def _build_session() -> requests.Session:
        retry = Retry(total=5, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=("GET",), respect_retry_after_header=True)
        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=retry))
        return session

    def _get(self, url: str, params: dict) -> dict:
        try:
            resp = self.session.get(url, params=params, timeout=self.timeout)
        except requests.RequestException as exc:
            raise WeatherError(f"Weather request failed ({type(exc).__name__})") from None
        try:
            payload = resp.json()  # Open-Meteo explains errors in the JSON body
        except ValueError:
            raise WeatherError(f"Non-JSON response (status={resp.status_code})") from None
        if resp.status_code >= 400 or payload.get("error"):
            raise WeatherError(f"Open-Meteo error (status={resp.status_code}): {payload.get('reason', 'unknown')}")
        time.sleep(self.pause_seconds)
        return payload

    def _to_frame(self, respondent: str, payload: dict) -> pd.DataFrame:
        hourly = payload.get("hourly")
        if not hourly or "time" not in hourly:
            raise WeatherError("Response has no hourly data")
        missing = [v for v in self.variables if v not in hourly]
        if missing:
            raise WeatherError(f"Response is missing variables: {missing}")
        df = pd.DataFrame({"period": pd.to_datetime(hourly["time"], format=TIME_FORMAT, utc=True)})
        df["respondent"] = pd.Series(respondent, index=df.index, dtype="string")
        for var in self.variables:
            df[var] = pd.to_numeric(pd.Series(hourly[var]), errors="coerce").astype("float64")
        return df

    def _base_params(self, lat: float, lon: float) -> dict:
        return {
            "latitude": lat, "longitude": lon,
            "hourly": ",".join(self.variables),
            "timezone": "UTC",             # same clock as the EIA data
            "temperature_unit": "celsius",
            "wind_speed_unit": "ms",
        }

    def fetch_observed(self, respondent: str, lat: float, lon: float, start, end) -> pd.DataFrame:
        """Historical (observed/reanalysis) hourly weather for a date range."""
        params = {**self._base_params(lat, lon), "start_date": _date(start), "end_date": _date(end)}
        return self._to_frame(respondent, self._get(ARCHIVE_URL, params))

    def fetch_forecast(self, respondent: str, lat: float, lon: float,
                       forecast_days: int = 3, issued_at: pd.Timestamp | None = None) -> pd.DataFrame:
        """Weather forecast, stamped with when we asked (`issued_at`)."""
        params = {**self._base_params(lat, lon), "forecast_days": forecast_days}
        df = self._to_frame(respondent, self._get(FORECAST_URL, params))
        df["issued_at"] = issued_at or pd.Timestamp.now(tz="UTC").floor("h")
        return df