import numpy as np
import pandas as pd
import pytest

from src.evaluation.operator_baselines import add_operator_ratio, score_operator
from src.features.build import build_features
from src.processing.curate import build_curated
from tests.synthetic import make_raw

@pytest.fixture(scope="module")
def biased():
    """Operator forecast that is systematically 12% too low, the CISO-style drift."""
    eia, wx = make_raw(respondents=("BA00", "BA01", "BA02"), days=200, glitches=False)
    eia.loc[(eia["type"] == "DF") & (eia["respondent"] == "BA00"), "value"] *= 0.88
    # BA02: the forecast is 25% too low, but only in the afternoon/evening hours (a shape problem)
    mask = (eia["type"] == "DF") & (eia["respondent"] == "BA02")
    eia.loc[mask, "value"] *= np.where(eia.loc[mask, "period"].dt.hour.between(15, 23), 0.75, 1.0)
    curated, _ = build_curated(eia, wx)
    return curated, build_features(curated)


def test_correction_removes_a_steady_bias_but_leaves_a_good_forecast_alone(biased):
    curated, feats = biased
    table = score_operator(feats, curated)
    assert table.loc["BA00", "operator_raw"] > 0.10                           # the biased region looks terrible
    assert table.loc["BA00", "operator_corrected"] < table.loc["BA00", "operator_raw"] / 3
    assert table.loc["BA01", "operator_corrected"] == pytest.approx(table.loc["BA01", "operator_raw"], abs=0.003)
    assert table.loc["BA00", "operator_bias_pct"] == pytest.approx(-12, abs=1)


def test_ratio_uses_only_information_up_to_the_origin(biased):
    curated, feats = biased
    cutoff = pd.Timestamp("2024-04-01T00:00", tz="UTC")
    altered = curated.copy()
    altered.loc[altered["period"] > cutoff, ["demand", "operator_forecast"]] *= 7
    before = add_operator_ratio(feats[feats["origin"] <= cutoff], curated)
    after = add_operator_ratio(feats[feats["origin"] <= cutoff], altered)
    for col in ("operator_ratio", "hour_ratio"):
        np.testing.assert_allclose(before[col].to_numpy(), after[col].to_numpy())


def test_hourly_correction_fixes_a_bias_that_only_hits_some_hours(biased):
    curated, feats = biased
    table = score_operator(feats, curated)
    assert table.loc["BA02", "operator_raw"] > 0.05
    assert table.loc["BA02", "operator_hourly"] < table.loc["BA02", "operator_raw"] / 3
    assert table.loc["BA02", "operator_hourly"] < table.loc["BA02", "operator_corrected"]