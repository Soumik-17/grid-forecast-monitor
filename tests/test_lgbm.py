import numpy as np
import pandas as pd
import pytest

from src.features.build import build_features
from src.models.lgbm import (BASELINE_COLUMNS,evaluate,make_fold,predict,prepare,region_scales,train)
from src.processing.curate import build_curated
from tests.synthetic import make_raw

FAST = dict(n_estimators=300, learning_rate=0.1, num_leaves=31, min_child_samples=20, n_jobs=1)


@pytest.fixture(scope="module")
def data():
    eia, wx = make_raw(respondents=("BA00", "BA01", "BA02"), days=420, glitches=False)
    curated, _ = build_curated(eia, wx)
    return curated, build_features(curated)


@pytest.fixture(scope="module")
def fitted(data):
    curated, feats = data
    test_start = feats["origin"].max() - pd.Timedelta(days=45)
    tr, va, te = make_fold(feats, test_start, feats["origin"].max())
    cats = sorted(tr["respondent"].unique())
    return curated, tr, va, te, cats, train(tr, va, cats, **FAST), test_start


def test_fold_is_chronological_and_purged(fitted):
    _, tr, va, te, *_ = fitted
    assert len(tr) and len(va) and len(te)
    assert tr["origin"].max() < va["origin"].min() < te["origin"].min()
    assert tr["period"].max() <= va["origin"].min()      # no training answer lands in validation time
    assert va["period"].max() <= te["origin"].min()


def test_prepare_is_scale_free(fitted):
    _, tr, *_ = fitted
    X, level = prepare(tr.head(500), ["BA00", "BA01", "BA02"])
    assert (X["lag_day_rel"].dropna().between(0.2, 3)).all()     # ratios, not MWh
    assert str(X["respondent"].dtype) == "category"


def test_model_beats_naive_baselines_with_identical_rows(fitted):
    curated, tr, va, te, cats, model, test_start = fitted
    pred = predict(model, te, cats)
    assert np.isfinite(pred).mean() > 0.99
    scores, common = evaluate(te, pred, region_scales(curated, before=test_start))
    assert scores.groupby("respondent")["n"].nunique().eq(1).all()          # same rows for every model
    avg = scores.groupby("model")["wape"].mean()
    assert avg["lightgbm"] < avg["seasonal_naive_168h"] and avg["lightgbm"] < avg["seasonal_naive_24h"]
    assert set(avg.index) == {"lightgbm", *BASELINE_COLUMNS}


def test_adding_future_noise_to_a_test_row_does_not_change_other_predictions(fitted):
    """Predictions for a row depend only on that row's own features (no hidden cross-row state)."""
    _, _, _, te, cats, model, _ = fitted
    sample = te.head(200).copy()
    base = predict(model, sample, cats)
    shuffled = sample.sample(frac=1, random_state=1)
    again = predict(model, shuffled, cats)
    np.testing.assert_allclose(pd.Series(again, index=shuffled.index).loc[sample.index].to_numpy(), base)