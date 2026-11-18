import pandas as pd
import pytest

from src.ingestion.cli import _locations, build_parser
from src.ingestion.storage import WEATHER_FORECAST_KEY, WEATHER_OBSERVED_KEY, ParquetStore
from src.ingestion.weather_client import HOURLY_VARIABLES, WeatherClient, WeatherError
from src.ingestion.weather_pipeline import archive_end, run_weather_forecast, run_weather_incremental


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload, self.status_code = payload, status

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, payload=None, status=200):
        self.payload, self.status, self.calls = payload, status, []

    def get(self, url, params, timeout):
        self.calls.append((url, params))
        return FakeResponse(self.payload, self.status)


def hourly_payload(start="2024-03-01T00:00", n=24, nulls=()):
    times = pd.date_range(start, periods=n, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
    hourly = {"time": times}
    for k, var in enumerate(HOURLY_VARIABLES):
        hourly[var] = [None if i in nulls else float(10 * k + i) for i in range(n)]
    return {"hourly": hourly}


def client_for(session):
    return WeatherClient(session=session, pause_seconds=0)


def test_observed_frame_schema_and_null_handling():
    session = FakeSession(hourly_payload(nulls=(3,)))
    df = client_for(session).fetch_observed("CISO", 34.05, -118.24, "2024-03-01", "2024-03-01")
    assert list(df.columns) == ["period", "respondent", *HOURLY_VARIABLES]
    assert str(df["period"].dt.tz) == "UTC" and df["temperature_2m"].isna().sum() == 1
    url, params = session.calls[0]
    assert "archive-api" in url and params["timezone"] == "UTC"
    assert params["start_date"] == "2024-03-01"


def test_forecast_is_stamped_with_issue_time():
    issued = pd.Timestamp("2024-03-01T06", tz="UTC")
    df = client_for(FakeSession(hourly_payload())).fetch_forecast("PJM", 39.95, -75.17, 3, issued)
    assert (df["issued_at"] == issued).all()


def test_api_error_body_raises_with_reason():
    session = FakeSession({"error": True, "reason": "bad range"}, status=400)
    with pytest.raises(WeatherError, match="bad range"):
        client_for(session).fetch_observed("CISO", 0, 0, "2024-03-01", "2024-03-02")


def test_missing_variable_is_rejected():
    payload = hourly_payload()
    del payload["hourly"]["cloud_cover"]
    with pytest.raises(WeatherError):
        client_for(FakeSession(payload)).fetch_observed("CISO", 0, 0, "2024-03-01", "2024-03-01")


def test_archive_end_respects_lag():
    assert archive_end(pd.Timestamp("2024-03-10T15", tz="UTC"), lag_days=5) == pd.Timestamp("2024-03-05T23", tz="UTC")


def test_forecast_history_is_kept_per_issue_time(tmp_path):
    store = ParquetStore(tmp_path, WEATHER_FORECAST_KEY)
    client = client_for(FakeSession(hourly_payload()))
    for issued in ("2024-03-01T06", "2024-03-01T12"):
        run_weather_forecast(client, store, {"CISO": (34.05, -118.24)}, 3, pd.Timestamp(issued, tz="UTC"))
    assert len(store.read()) == 48  # two snapshots x 24 hours, both preserved


def test_weather_incremental_restarts_from_latest_minus_lookback(tmp_path):
    store = ParquetStore(tmp_path, WEATHER_OBSERVED_KEY)
    seed = client_for(FakeSession(hourly_payload())).fetch_observed("CISO", 0, 0, "2024-03-01", "2024-03-01")
    store.upsert(seed)

    class Spy:
        calls = []
        def fetch_observed(self, respondent, lat, lon, start, end):
            self.calls.append((respondent, start, end))
            return seed.iloc[0:0]

    spy = Spy()
    run_weather_incremental(spy, store, {"CISO": (0, 0), "PJM": (1, 1)}, lookback_hours=10,
                            end=pd.Timestamp("2024-03-03T23", tz="UTC"))
    assert [c[0] for c in spy.calls] == ["CISO"]
    assert spy.calls[0][1] == pd.Timestamp("2024-03-01T13", tz="UTC")


def test_cli_parser_and_location_lookup():
    assert build_parser().parse_args(["weather-forecast", "--forecast-days", "2"]).forecast_days == 2
    with pytest.raises(SystemExit):
        _locations(["NOPE"])