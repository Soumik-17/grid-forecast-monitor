"""Forecast accuracy metrics. All are NaN-safe: pairs with a missing value are dropped."""
from __future__ import annotations

import numpy as np


def _pair(y, yhat) -> tuple[np.ndarray, np.ndarray]:
    y, yhat = np.asarray(y, dtype=float), np.asarray(yhat, dtype=float)
    keep = ~(np.isnan(y) | np.isnan(yhat))
    return y[keep], yhat[keep]


def wape(y, yhat) -> float:
    """Weighted absolute percentage error: sum|error| / sum|actual|. Scale-free, robust to small values."""
    y, yhat = _pair(y, yhat)
    return float(np.abs(y - yhat).sum() / np.abs(y).sum()) if len(y) else float("nan")


def seasonal_scale(y_train, m: int = 168) -> float:
    """Mean absolute error of the seasonal-naive forecast on the training data (MASE denominator)."""
    y_train = np.asarray(y_train, dtype=float)
    return float(np.nanmean(np.abs(y_train[m:] - y_train[:-m])))


def mase(y, yhat, scale: float) -> float:
    """Mean absolute scaled error. 1.0 = as good as seasonal naive in-sample; below 1.0 is better."""
    y, yhat = _pair(y, yhat)
    return float(np.abs(y - yhat).mean() / scale) if len(y) else float("nan")


def pinball(y, y_quantile, q: float) -> float:
    """Pinball (quantile) loss for quantile level q. Used from Phase 2 for P10/P50/P90 forecasts."""
    y, yq = _pair(y, y_quantile)
    diff = y - yq
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff))) if len(y) else float("nan")