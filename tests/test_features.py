import numpy as np
import pandas as pd
import pytest

from src.evaluation.backtest import seasonal_naive
from src.features.build import FEATURE_COLUMNS, HORIZON, build_features, time_split
from src.processing.curate import build_curated
from tests.synthetic import make_raw


@pytest.fixture(scope="module")
def curated():
    eia, wx = make_raw(respondents=("CISO", "PJM"), days=140, glitches=False)
    return build_curated(eia, wx)[0]


@pytest.fixture(scope="module")
def feats(curated):
    return build_features(curated)


def test_shape_one_row_per_origin_horizon(feats):
    per = feats.groupby(["respondent", "origin"]).size()
    assert (per == HORIZON).all()
    assert feats["horizon"].min() == 1 and feats["horizon"].max() == HORIZON
    assert (feats["period"] - feats["origin"] == pd.to_timedelta(feats["horizon"], unit="h")).all()


def test_no_future_demand_leaks_into_features(curated):
    """Corrupt every demand value after time T; features for origins up to T must not change."""
    cutoff = pd.Timestamp("2024-03-01T00:00", tz="UTC")
    corrupted = curated.copy()
    corrupted.loc[corrupted["period"] > cutoff, "demand"] *= 10
    a, b = build_features(curated), build_features(corrupted)
    a, b = a[a["origin"] <= cutoff].reset_index(drop=True), b[b["origin"] <= cutoff].reset_index(drop=True)
    inputs = [c for c in FEATURE_COLUMNS if c not in ("temp_mean_24h",)]  # weather is untouched too
    pd.testing.assert_frame_equal(a[inputs + ["respondent", "origin"]], b[inputs + ["respondent", "origin"]])
    assert not np.allclose(a["y"], b["y"])           # sanity: the targets DID change


def test_demand_lags_match_the_backtest_baselines(curated, feats):
    """lag_day / lag_week must equal the seasonal-naive forecasts the backtest scores."""
    resp, origin = "PJM", feats["origin"].iloc[len(feats) // 2]
    g = curated[curated["respondent"] == resp].set_index("period").sort_index()
    rows = feats[(feats["respondent"] == resp) & (feats["origin"] == origin)].sort_values("horizon")
    history, future = g.loc[:origin], g.loc[origin + pd.Timedelta(hours=1): origin + pd.Timedelta(hours=HORIZON)]
    np.testing.assert_allclose(rows["lag_day"], seasonal_naive(24)(history, future))
    np.testing.assert_allclose(rows["lag_week"], seasonal_naive(168)(history, future))


def test_calendar_uses_local_time_and_holidays(feats):
    def row(ts):
        return feats[(feats["respondent"] == "CISO") & (feats["period"] == pd.Timestamp(ts, tz="UTC"))].iloc[0]
    assert row("2024-01-15T08:00")["hour"] == 0 and row("2024-01-15T08:00")["is_holiday"] == 1   # MLK day, local midnight
    assert row("2024-01-16T07:00")["hour"] == 23 and row("2024-01-16T07:00")["is_holiday"] == 1  # still Jan 15 locally
    assert row("2024-01-16T08:00")["is_holiday"] == 0


def test_degree_features(feats):
    t = feats["temperature_2m"]
    np.testing.assert_allclose(feats["heating_degree"], np.maximum(0, 18 - t))
    np.testing.assert_allclose(feats["cooling_degree"], np.maximum(0, t - 18))


def test_time_split_is_chronological_and_purged(feats):
    train, val, test = time_split(feats, test_days=30, val_days=20)
    assert len(train) and len(val) and len(test)
    assert train["origin"].max() < val["origin"].min() < test["origin"].min()
    assert train["period"].max() <= val["origin"].min()    # no training answer lands in validation time
    assert val["period"].max() <= test["origin"].min()
    assert not set(train.index) & set(val.index) and not set(val.index) & set(test.index)