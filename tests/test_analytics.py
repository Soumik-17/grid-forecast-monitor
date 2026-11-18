import numpy as np
import pandas as pd
import pytest

from src.analytics.accuracy import daily_accuracy, hourly_bias_profile, rolling_accuracy
from src.analytics.build import build_analytics, data_quality_table, write_analytics
from src.analytics.calibration import add_calibrated_forecasts
from src.analytics.drift import detect_level_shifts
from src.processing.curate import build_curated
from tests.synthetic import make_raw

START = pd.Timestamp("2024-01-01", tz="UTC")
STEP_DAY = 200


@pytest.fixture(scope="module")
def curated():
    """CISO: forecast 25% low in daytime hours only. PJM: clean. SWPP: forecast jumps +10% on day 200.
    ISNE: forecast steadily 6% low."""
    eia, wx = make_raw(respondents=("CISO", "PJM", "SWPP", "ISNE"), days=420, glitches=False)
    df = (eia["type"] == "DF")
    hour = eia["period"].dt.hour
    eia.loc[df & (eia["respondent"] == "CISO") & hour.between(17, 23), "value"] *= 0.75
    eia.loc[df & (eia["respondent"] == "SWPP") & (eia["period"] >= START + pd.Timedelta(days=STEP_DAY)), "value"] *= 1.10
    eia.loc[df & (eia["respondent"] == "ISNE"), "value"] *= 0.94
    return build_curated(eia, wx)[0]


@pytest.fixture(scope="module")
def results(curated):
    return build_analytics(curated, now=curated["period"].max() + pd.Timedelta(hours=5))


def test_calibration_uses_only_data_at_least_a_day_old(curated):
    cutoff = START + pd.Timedelta(days=300)
    altered = curated.copy()
    altered.loc[altered["period"] >= cutoff, "demand"] *= 5
    a, b = add_calibrated_forecasts(curated), add_calibrated_forecasts(altered)
    early = a["period"] < cutoff + pd.Timedelta(hours=24)
    for col in ("forecast_scaled", "forecast_hourly"):
        np.testing.assert_allclose(a.loc[early, col].to_numpy(), b.loc[early, col].to_numpy(), equal_nan=True)


def test_calibration_fixes_what_it_should_and_only_that(results):
    daily = results["daily_accuracy"]
    s = daily.groupby(["respondent", "model"])[["abs_err", "demand"]].sum()
    wape = (s["abs_err"] / s["demand"]).unstack("model")
    assert wape.loc["ISNE", "raw"] > 0.05 and wape.loc["ISNE", "scaled"] < wape.loc["ISNE", "raw"] / 3
    assert wape.loc["CISO", "hourly"] < wape.loc["CISO", "raw"] / 3
    assert wape.loc["CISO", "hourly"] < wape.loc["CISO", "scaled"]        # a daytime-only gap needs the hourly fix
    assert wape.loc["PJM", "hourly"] < 0.02                                # a clean region stays clean


def test_daily_accuracy_matches_a_hand_calculation(curated, results):
    day = START + pd.Timedelta(days=100)
    g = curated[(curated["respondent"] == "PJM") & (curated["period"] >= day) & (curated["period"] < day + pd.Timedelta(days=1))]
    expected = (g["operator_forecast"] - g["demand"]).abs().sum() / g["demand"].sum()
    row = results["daily_accuracy"].query("respondent == 'PJM' and model == 'raw'").set_index("date").loc[day]
    assert row["abs_err"] / row["demand"] == pytest.approx(expected)
    assert row["hours"] == 24


def test_rolling_bias_recovers_the_injected_bias(results):
    r = results["rolling_accuracy"]
    last = r[r["date"] == r["date"].max()].set_index(["respondent", "model"])["bias_pct"]
    assert last[("ISNE", "raw")] == pytest.approx(-6.0, abs=0.5)
    assert last[("SWPP", "raw")] == pytest.approx(10.0, abs=0.7)
    assert abs(last[("PJM", "raw")]) < 0.5


def test_level_shift_detector_finds_the_regime_change_and_nothing_else(results):
    shifts = results["level_shifts"]
    swpp = shifts[shifts["respondent"] == "SWPP"]
    assert len(swpp) == 1
    assert abs((swpp["date"].iloc[0] - (START + pd.Timedelta(days=STEP_DAY))).days) <= 7
    assert swpp["step_pp"].iloc[0] == pytest.approx(10.0, abs=1.5)
    assert shifts[shifts["respondent"].isin(["PJM", "ISNE"])].empty        # steady bias is not a shift


def test_detector_ignores_noise_and_slow_drift():
    idx = pd.date_range("2024-01-01", periods=500, freq="D", tz="UTC")
    rng = np.random.default_rng(1)
    drift = pd.Series(np.linspace(0, -6, 500) + rng.normal(0, 0.5, 500), index=idx)   # 6 pp over 500 days
    assert detect_level_shifts(drift).empty


def test_status_flags_the_right_regions_for_the_right_reasons(results):
    s = results["status"].set_index("respondent")
    assert s.loc["PJM", "status"] == "OK"
    assert s.loc["ISNE", "status"] == "ALERT" and "bias" in s.loc["ISNE", "reasons"]
    assert s.loc["SWPP", "status"] == "ALERT"
    assert s.loc["CISO", "status"] == "ALERT" and "across hours of the day" in s.loc["CISO", "reasons"]


def test_hourly_bias_profile_shows_the_daytime_gap(results):
    p = results["hourly_bias"]
    ciso = p[p["respondent"] == "CISO"].groupby("local_hour")["bias_pct"].mean()
    pjm = p[p["respondent"] == "PJM"].groupby("local_hour")["bias_pct"].mean()
    assert ciso.min() < -15 and ciso.max() > -5          # deep gap in some hours, none in others
    assert pjm.abs().max() < 2


def test_data_quality_counts_gaps_quarantine_and_freshness():
    eia, wx = make_raw(days=60, glitches=True)           # CISO has known glitches
    curated, quarantine = build_curated(eia, wx)
    now = curated["period"].max() + pd.Timedelta(hours=30)
    q = data_quality_table(curated, quarantine["eia"], now).set_index("respondent")
    assert q.loc["CISO", "longest_gap_hours"] == 10 and q.loc["CISO", "quarantined_rows"] == 1
    assert q.loc["CISO", "outlier_hours"] >= 1 and q.loc["CISO", "missing_demand_pct"] > 0
    assert q.loc["PJM", "quarantined_rows"] == 0 and q.loc["PJM", "longest_gap_hours"] == 0
    assert q.loc["PJM", "lag_hours"] == pytest.approx(30.0)


def test_league_table_ranks_alerts_first_and_everything_is_written(results, tmp_path):
    league = results["league"]
    assert len(league) == 4 and league["status"].iloc[0] == "ALERT" and league["status"].iloc[-1] == "OK"
    assert {"wape_raw", "wape_hourly", "bias_raw_pct", "gain_hourly_pct", "peak_wape_raw", "lag_hours"} <= set(league.columns)
    write_analytics(results, tmp_path)
    assert {p.stem for p in tmp_path.glob("*.parquet")} == set(results)