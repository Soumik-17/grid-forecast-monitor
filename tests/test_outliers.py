import pandas as pd

from src.processing.curate import clean_demand


def test_corroborated_peak_is_kept_but_uncorroborated_spike_is_flagged():
    idx = pd.date_range("2024-01-01", periods=24 * 14, freq="h", tz="UTC")
    demand = pd.Series(10000.0, index=idx)
    forecast = demand.copy()
    demand.iloc[200:206] = 18000.0
    forecast.iloc[200:206] = 17000.0          # real heat-wave peak: the operator saw it coming too
    demand.iloc[250] = 50000.0                # glitch: the operator's forecast did not move
    out = clean_demand(demand, reference=forecast)
    assert not out["demand_outlier"].iloc[200:206].any() and out["demand"].iloc[200:206].eq(18000.0).all()
    assert out["demand_outlier"].iloc[250]
    assert clean_demand(demand)["demand_outlier"].iloc[200:206].all()   # no reference -> old behaviour

def test_missing_reference_only_flags_extreme_deviations():
    idx = pd.date_range("2024-01-01", periods=24 * 14, freq="h", tz="UTC")
    demand = pd.Series(10000.0, index=idx)
    forecast = pd.Series(float("nan"), index=idx)      # operator forecast unavailable everywhere
    demand.iloc[200:204] = 18000.0                     # +80%: a plausible real peak, cannot be disproved
    demand.iloc[250] = 60000.0                         # +500%: absurd
    out = clean_demand(demand, reference=forecast)
    assert not out["demand_outlier"].iloc[200:204].any()
    assert out["demand_outlier"].iloc[250]