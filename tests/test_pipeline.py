import json

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.ingestion.storage import EIA_KEY, ParquetStore
from src.ingestion.weather_client import HOURLY_VARIABLES
from src.pipeline.publish import publish_bundle
from src.pipeline.refresh import RefreshConfig, StaleDataError, run
from tests.synthetic import make_raw

REGIONS = ("CISO", "PJM", "SWPP")
START = pd.Timestamp("2024-01-01", tz="UTC")
APP = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src" / "dashboard" / "app.py")


def _utc(ts):
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


class FakeEIA:
    """Stands in for the EIA API: serves slices of a synthetic history and records the requests."""
    def __init__(self, frame):
        self.frame, self.calls = frame, []

    def fetch_region_data(self, respondents, types, start, end):
        self.calls.append((list(respondents), _utc(start), _utc(end)))
        f = self.frame
        keep = (f["respondent"].isin(respondents) & f["type"].isin(types)
                & (f["period"] >= _utc(start)) & (f["period"] <= _utc(end)))
        return f.loc[keep, ["period", "respondent", "type", "value"]].reset_index(drop=True)


class FakeWeather:
    """Stands in for Open-Meteo: whole days, like the real archive."""
    def __init__(self, frame):
        self.frame, self.calls = frame, []

    def fetch_observed(self, respondent, lat, lon, start, end):
        self.calls.append((respondent, _utc(start), _utc(end)))
        low, high = _utc(start).normalize(), _utc(end).normalize() + pd.Timedelta(days=1)
        f = self.frame
        keep = (f["respondent"] == respondent) & (f["period"] >= low) & (f["period"] < high)
        return f.loc[keep, ["period", "respondent", *HOURLY_VARIABLES]].reset_index(drop=True)


@pytest.fixture(scope="module")
def history():
    eia, wx = make_raw(respondents=REGIONS, days=60, glitches=False)
    return FakeEIA(eia), FakeWeather(wx)


def make_cfg(tmp_path, **kw):
    return RefreshConfig(raw_dir=tmp_path / "raw", curated_dir=tmp_path / "curated",
                         analytics_dir=tmp_path / "analytics", published_dir=tmp_path / "published",
                         respondents=REGIONS, start="2024-01-01", publish_hourly_days=10, **kw)


def test_first_run_bootstraps_everything_from_nothing(tmp_path, history):
    eia, wx = history
    eia.calls.clear()
    now = pd.Timestamp("2024-02-01T00:00", tz="UTC")
    out = run(make_cfg(tmp_path), eia, wx, now)
    assert set(out["ingest"]) == {"eia_backfill", "weather_backfill"}          # nothing existed, so: backfill
    assert eia.calls[0][1] == START                                            # ...starting at the configured date
    assert (tmp_path / "curated" / "hourly.parquet").exists()
    assert (tmp_path / "analytics" / "league.parquet").exists()
    assert (tmp_path / "published" / "manifest.json").exists()
    curated = pd.read_parquet(tmp_path / "curated" / "hourly.parquet")
    assert curated["period"].max() == now and set(curated["respondent"]) == set(REGIONS)
    assert set(out["steps"]) == {"ingest", "curate", "analytics", "write", "publish"}


def test_second_run_only_fetches_what_is_new_and_is_idempotent(tmp_path, history):
    eia, wx = history
    cfg = make_cfg(tmp_path)
    run(cfg, eia, wx, pd.Timestamp("2024-02-01T00:00", tz="UTC"))
    eia.calls.clear()
    later = pd.Timestamp("2024-02-10T00:00", tz="UTC")
    out = run(cfg, eia, wx, later)
    assert set(out["ingest"]) == {"eia_incremental", "weather_incremental"}
    first_request_start = eia.calls[0][1]
    assert first_request_start == pd.Timestamp("2024-01-29T00:00", tz="UTC")   # last hour minus the 72h lookback
    store = ParquetStore(cfg.raw_dir / "eia" / "region_data", EIA_KEY)
    rows = len(store.read())
    assert store.latest_period("CISO") == later
    run(cfg, eia, wx, later)                                                   # same moment again: nothing changes
    assert len(ParquetStore(cfg.raw_dir / "eia" / "region_data", EIA_KEY).read()) == rows


def test_published_bundle_is_trimmed_and_described(tmp_path, history):
    eia, wx = history
    cfg = make_cfg(tmp_path)
    out = run(cfg, eia, wx, pd.Timestamp("2024-02-20T00:00", tz="UTC"))
    published = {p.stem for p in (tmp_path / "published").glob("*.parquet")}
    assert published == {p.stem for p in (tmp_path / "analytics").glob("*.parquet")}
    hourly = pd.read_parquet(tmp_path / "published" / "hourly_forecasts.parquet")
    assert (hourly["period"].max() - hourly["period"].min()) <= pd.Timedelta(days=10)
    assert len(hourly) < len(pd.read_parquet(tmp_path / "analytics" / "hourly_forecasts.parquet"))
    manifest = json.loads((tmp_path / "published" / "manifest.json").read_text())
    assert manifest["regions"] == 3 and manifest["latest_demand"].startswith("2024-02-20")
    assert out["manifest"] == manifest


def test_stale_data_fails_the_run_but_still_publishes(tmp_path, history):
    eia, wx = history
    cfg = make_cfg(tmp_path)
    run(cfg, eia, wx, pd.Timestamp("2024-02-01T00:00", tz="UTC"))
    with pytest.raises(StaleDataError, match="CISO"):
        run(cfg, now=pd.Timestamp("2024-02-10T00:00", tz="UTC"), skip_ingest=True)   # no new data for 9 days
    assert json.loads((tmp_path / "published" / "manifest.json").read_text())["built_at"].startswith("2024-02-10")


def test_step_summary_is_written_for_github(tmp_path, history, monkeypatch):
    eia, wx = history
    summary_file = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    run(make_cfg(tmp_path), eia, wx, pd.Timestamp("2024-02-01T00:00", tz="UTC"))
    text = summary_file.read_text()
    assert "Data through **2024-02-01 00:00 UTC**" in text and "| Region | Status |" in text
    assert all(f"| {r} |" in text for r in REGIONS)


def test_clean_rerun_removes_stale_quarantine_file(tmp_path, history):
    eia, wx = history
    cfg = make_cfg(tmp_path)
    cfg.curated_dir.mkdir(parents=True)
    leftover = cfg.curated_dir / "quarantine_eia.parquet"
    pd.DataFrame({"x": [1]}).to_parquet(leftover)
    run(cfg, eia, wx, pd.Timestamp("2024-02-01T00:00", tz="UTC"))               # synthetic data has no bad rows
    assert not leftover.exists()


def test_dashboard_reads_the_published_bundle_and_shows_when_it_last_ran(tmp_path, history, monkeypatch):
    eia, wx = history
    run(make_cfg(tmp_path), eia, wx, pd.Timestamp("2024-02-20T00:00", tz="UTC"))
    monkeypatch.setenv("ANALYTICS_DIR", str(tmp_path / "published"))
    for page in ("Overview", "Region drill-down", "Data quality", "Findings"):
        app = AppTest.from_file(APP, default_timeout=90).run()
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
    assert any("Pipeline last ran" in c.value for c in app.sidebar.caption)


def test_bundle_without_hourly_file_is_rejected_cleanly(tmp_path):
    with pytest.raises(FileNotFoundError):
        publish_bundle(tmp_path / "no_analytics_here", tmp_path / "out")