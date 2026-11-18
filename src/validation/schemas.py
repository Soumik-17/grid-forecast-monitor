"""Pandera schemas that define what a *valid* raw row looks like."""
from __future__ import annotations

from typing import Iterable

import pandas as pd
import pandera.pandas as pa

from ..ingestion.weather_client import HOURLY_VARIABLES

UTC = pd.DatetimeTZDtype(tz="UTC")

# Physically plausible bounds for each weather variable (units match the API request).
WEATHER_RANGES: dict[str, tuple[float, float]] = {
    "temperature_2m": (-60, 60),         # degrees C
    "apparent_temperature": (-80, 80),   # degrees C
    "relative_humidity_2m": (0, 100),    # %
    "wind_speed_10m": (0, 100),          # m/s
    "cloud_cover": (0, 100),             # %
    "shortwave_radiation": (0, 1500),    # W/m2
}


def eia_schema(respondents: Iterable[str] | None = None) -> pa.DataFrameSchema:
    respondent_checks = [pa.Check.isin(list(respondents))] if respondents else []
    return pa.DataFrameSchema(
        {
            "period": pa.Column(UTC, coerce=True, nullable=False),
            "respondent": pa.Column("string", coerce=True, nullable=False, checks=respondent_checks),
            "type": pa.Column("string", coerce=True, nullable=False, checks=pa.Check.isin(["D", "DF"])),
            # Demand or forecast of 0 (or below) is a reporting glitch, not a real value.
            "value": pa.Column(float, coerce=True, nullable=True,
                               checks=pa.Check.in_range(0, 1_000_000, include_min=False)),
            "ingested_at": pa.Column(UTC, coerce=True, nullable=False),
        },
        unique=["period", "respondent", "type"],
        strict=False,
    )


def weather_schema(respondents: Iterable[str] | None = None) -> pa.DataFrameSchema:
    respondent_checks = [pa.Check.isin(list(respondents))] if respondents else []
    columns = {
        "period": pa.Column(UTC, coerce=True, nullable=False),
        "respondent": pa.Column("string", coerce=True, nullable=False, checks=respondent_checks),
        "ingested_at": pa.Column(UTC, coerce=True, nullable=False),
    }
    for var in HOURLY_VARIABLES:
        lo, hi = WEATHER_RANGES[var]
        columns[var] = pa.Column(float, coerce=True, nullable=True, checks=pa.Check.in_range(lo, hi))
    return pa.DataFrameSchema(columns, unique=["period", "respondent"], strict=False)