"""A thin, well-behaved client for the EIA Open Data API v2.

Responsibilities (and nothing more): build requests, retry transient failures,
page through results, and return a clean DataFrame. Storage lives elsewhere.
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

BASE_URL = "https://api.eia.gov/v2"
REGION_DATA_ROUTE = "electricity/rto/region-data"
MAX_PAGE_SIZE = 5000          # EIA returns at most 5000 rows per request
HOURLY_FORMAT = "%Y-%m-%dT%H"  # how EIA formats hourly (UTC) periods
RAW_COLUMNS = ["period", "respondent", "type", "value"]


class EIAError(RuntimeError):
    """Raised when the API fails or returns something we can't trust."""


def _fmt(ts: pd.Timestamp | str) -> str:
    """Format a timestamp the way the EIA API expects, always in UTC."""
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.strftime(HOURLY_FORMAT)


def _to_frame(rows: list[dict]) -> pd.DataFrame:
    """Turn raw JSON rows into a typed DataFrame with a stable schema."""
    if not rows:
        return pd.DataFrame({
            "period": pd.Series(dtype="datetime64[ns, UTC]"),
            "respondent": pd.Series(dtype="string"),
            "type": pd.Series(dtype="string"),
            "value": pd.Series(dtype="float64"),
        })
    df = pd.DataFrame(rows)
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise EIAError(f"API response is missing expected columns: {sorted(missing)}")
    df = df[RAW_COLUMNS].copy()
    df["period"] = pd.to_datetime(df["period"], format=HOURLY_FORMAT, utc=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce").astype("float64")  # strings/nulls -> stable float schema
    df["respondent"] = df["respondent"].astype("string")
    df["type"] = df["type"].astype("string")
    return df


class EIAClient:
    def __init__(
        self,
        api_key: str,
        session: requests.Session | None = None,
        page_size: int = MAX_PAGE_SIZE,
        pause_seconds: float = 0.25,
        timeout: int = 60,
    ):
        if not api_key:
            raise ValueError("api_key is required")
        if not 1 <= page_size <= MAX_PAGE_SIZE:
            raise ValueError(f"page_size must be between 1 and {MAX_PAGE_SIZE}")
        self.api_key = api_key
        self.page_size = page_size
        self.pause_seconds = pause_seconds
        self.timeout = timeout
        self.session = session or self._build_session()

    @staticmethod
    def _build_session() -> requests.Session:
        """Session that automatically retries rate limits and 5xx errors with backoff."""
        retry = Retry(
            total=5,
            backoff_factor=1.0,  # waits 1s, 2s, 4s, ...
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
            respect_retry_after_header=True,
        )
        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=retry))
        return session

    def _get(self, route: str, params: Sequence[tuple[str, object]]) -> dict:
        url = f"{BASE_URL}/{route.strip('/')}/"
        try:
            resp = self.session.get(
                url, params=[("api_key", self.api_key), *params], timeout=self.timeout
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            # requests puts the full URL (including api_key) in its messages, so we
            # re-raise a sanitized error to keep the key out of logs and tracebacks.
            status = getattr(getattr(exc, "response", None), "status_code", None)
            raise EIAError(f"EIA request failed for {route} (status={status}, {type(exc).__name__})") from None
        payload = resp.json()
        if "response" not in payload:
            raise EIAError(f"Unexpected payload for {route}: keys={list(payload)}")
        return payload["response"]

    def _paginate(self, route: str, params: list[tuple[str, object]]) -> list[dict]:
        rows: list[dict] = []
        offset, total = 0, None
        while True:
            page_params = [*params, ("offset", offset), ("length", self.page_size)]
            response = self._get(route, page_params)
            if response.get("warnings"):
                logger.warning("EIA warnings: %s", response["warnings"])
            total = int(response["total"]) if total is None else total  # total arrives as a string
            page = response.get("data", [])
            rows.extend(page)
            offset += len(page)
            if not page or offset >= total:
                break
            time.sleep(self.pause_seconds)  # be polite between pages
        if len(rows) != total:
            raise EIAError(f"Expected {total} rows but received {len(rows)}; refusing partial data")
        return rows

    def fetch_region_data(
        self,
        respondents: Sequence[str],
        types: Sequence[str],
        start: pd.Timestamp | str,
        end: pd.Timestamp | str,
    ) -> pd.DataFrame:
        """Hourly (UTC) region data for the given balancing authorities and series types."""
        params: list[tuple[str, object]] = [
            ("frequency", "hourly"),
            ("data[0]", "value"),
            ("start", _fmt(start)),
            ("end", _fmt(end)),
            # Sort on a full unique key; otherwise rows that tie on `period` can shuffle
            # between pages and you silently get duplicates/gaps.
            ("sort[0][column]", "period"), ("sort[0][direction]", "asc"),
            ("sort[1][column]", "respondent"), ("sort[1][direction]", "asc"),
            ("sort[2][column]", "type"), ("sort[2][direction]", "asc"),
        ]
        params += [("facets[respondent][]", r) for r in respondents]
        params += [("facets[type][]", t) for t in types]
        rows = self._paginate(f"{REGION_DATA_ROUTE}/data", params)
        return _to_frame(rows)

    def list_respondents(self) -> pd.DataFrame:
        """Ask the API which respondent codes exist (use this to validate your config)."""
        response = self._get(f"{REGION_DATA_ROUTE}/facet/respondent", [])
        return pd.DataFrame(response.get("facets", []))