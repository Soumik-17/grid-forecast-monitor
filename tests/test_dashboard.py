from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.analytics.build import build_analytics, write_analytics
from src.processing.curate import build_curated
from tests.synthetic import make_raw

APP = str(Path(__file__).resolve().parents[1] / "src" / "dashboard" / "app.py")
PAGES = ["Overview", "Region drill-down", "Data quality", "Findings"]


@pytest.fixture(scope="module")
def analytics_dir(tmp_path_factory):
    """Analytics tables for 3 regions: CISO (daytime-only bias), PJM (clean), SWPP (+10% regime change)."""
    folder = tmp_path_factory.mktemp("analytics")
    eia, wx = make_raw(respondents=("CISO", "PJM", "SWPP"), days=420, glitches=False)
    forecast = eia["type"] == "DF"
    eia.loc[forecast & (eia["respondent"] == "CISO") & eia["period"].dt.hour.between(17, 23), "value"] *= 0.75
    eia.loc[forecast & (eia["respondent"] == "SWPP") & (eia["period"] >= "2024-07-18"), "value"] *= 1.10
    curated, _ = build_curated(eia, wx)
    write_analytics(build_analytics(curated, now=curated["period"].max() + pd.Timedelta(hours=100)), folder)
    return folder


def open_app(monkeypatch, folder, page=None):
    monkeypatch.setenv("ANALYTICS_DIR", str(folder))
    app = AppTest.from_file(APP, default_timeout=90).run()
    if page:
        app.sidebar.radio[0].set_value(page).run()
    return app


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_errors(monkeypatch, analytics_dir, page):
    assert not open_app(monkeypatch, analytics_dir, page).exception


def test_overview_flags_stale_data_and_the_right_regions(monkeypatch, analytics_dir):
    app = open_app(monkeypatch, analytics_dir, "Overview")
    assert app.warning and "days old" in app.warning[0].value
    kpis = {m.label: m.value for m in app.metric}
    assert int(kpis["ALERT"]) == 2 and int(kpis["OK"]) == 1


def test_loosening_thresholds_changes_the_statuses(monkeypatch, analytics_dir):
    app = open_app(monkeypatch, analytics_dir, "Overview")
    assert [s.label.split(" (")[0] for s in app.slider] == [
        "ALERT if |28-day bias| is at least", "ALERT if bias spread across hours is at least",
        "ALERT if bias grew at least", "ALERT if error is at least"]
    app.slider[0].set_value(15.0).run()      # bias: alert only above 15% (CISO and SWPP drop to WATCH on bias)
    app.slider[1].set_value(40.0).run()      # hour-of-day spread: alert only above 40 pp
    kpis = {m.label: m.value for m in app.metric}
    assert int(kpis["ALERT"]) == 1 and int(kpis["WATCH"]) == 1      # SWPP still alerts: error is ~29x its usual level
    app.slider[3].set_value(50.0).run()      # ...until that rule is loosened too
    kpis = {m.label: m.value for m in app.metric}
    assert int(kpis["ALERT"]) == 0 and int(kpis["WATCH"]) == 2


def test_region_page_shows_the_selected_region(monkeypatch, analytics_dir):
    app = open_app(monkeypatch, analytics_dir, "Region drill-down")
    app.selectbox[0].set_value("CISO").run()
    assert not app.exception
    assert {m.label: m.value for m in app.metric}["Status"] == "ALERT"


def test_missing_data_gives_a_helpful_message(monkeypatch, tmp_path):
    app = open_app(monkeypatch, tmp_path / "nothing_here")
    assert app.error and "analytics.build" in app.error[0].value