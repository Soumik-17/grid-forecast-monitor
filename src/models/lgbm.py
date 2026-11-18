from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import pandas as pd
import numpy as np

from ..evaluation.metrics import mase, seasonal_scale, wape
from ..features.build import CALENDAR_FEATURES,HORIZON, WEATHER_FEATURES

REL_FEATURES = ["lag_day_rel", "lag_week_rel", "y_origin_rel", "mean_24h_rel"]
MODEL_FEATURES = ["horizon", "mean_168h", *CALENDAR_FEATURES, *WEATHER_FEATURES, *REL_FEATURES, "respondent"]
# Baselines are read straight from the feature table, so every model is scored on identical rows.
BASELINE_COLUMNS = {"seasonal_naive_24h": "lag_day", "seasonal_naive_168h": "lag_week",
                    "operator_day_ahead": "operator_forecast"}


def _utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def prepare(df: pd.DataFrame, categories: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Scale-free inputs. `mean_168h` (the region's recent level) turns MWh into ratios, so one
    model can learn the daily / weekly / weather *shape* shared by a small region and a huge one."""
    level = df["mean_168h"]
    X = df.assign(
        lag_day_rel=df["lag_day"] / level,
        lag_week_rel=df["lag_week"] / level,
        y_origin_rel=df["y_origin"] / level,
        mean_24h_rel=df["mean_24h"] / level,
        respondent=pd.Categorical(df["respondent"], categories=categories),
    )
    return X[MODEL_FEATURES], level


def train(train_df: pd.DataFrame, val_df: pd.DataFrame, categories: list[str],
          quantile: float = 0.5, **overrides) -> lgb.LGBMRegressor:
    """Predict demand as a RATIO to recent level, using quantile loss (0.5 = the median, i.e. L1)."""
    def xy(df):
        X, level = prepare(df, categories)
        y = df["y"] / level
        ok = y.notna() & np.isfinite(y) & level.notna()
        return X[ok], y[ok]

    X_tr, y_tr = xy(train_df)
    X_va, y_va = xy(val_df)
    params = dict(objective="quantile", alpha=quantile, n_estimators=3000, learning_rate=0.05,
                  num_leaves=63, min_child_samples=200, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, reg_lambda=1.0, random_state=0, n_jobs=-1,
                  deterministic=True, force_row_wise=True, verbose=-1)
    params.update(overrides)
    model = lgb.LGBMRegressor(**params)
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
              callbacks=[lgb.early_stopping(100, verbose=False)])   # stop when validation stops improving
    return model


def predict(model: lgb.LGBMRegressor, df: pd.DataFrame, categories: list[str]) -> np.ndarray:
    X, level = prepare(df, categories)
    return model.predict(X) * level.to_numpy()          # ratio back to MWh


def make_fold(df: pd.DataFrame, test_start, test_end, val_days: int = 90, horizon: int = HORIZON):
    """Chronological train / validation / test by forecast origin, with a purge gap so no
    training or validation answer lands inside the next period."""
    test_start, test_end = _utc(test_start), _utc(test_end)
    val_start = test_start - pd.Timedelta(days=val_days)
    purge = pd.Timedelta(hours=horizon)
    test = df[(df["origin"] >= test_start) & (df["origin"] <= test_end)]
    val = df[(df["origin"] >= val_start) & (df["origin"] <= test_start - purge)]
    train_df = df[df["origin"] <= val_start - purge]
    return train_df, val, test


def region_scales(curated: pd.DataFrame, before) -> dict[str, float]:
    """MASE denominators from demand strictly before the test period."""
    before = _utc(before)
    scales = {}
    for resp, g in curated[curated["period"] < before].groupby("respondent"):
        scales[str(resp)] = seasonal_scale(g.sort_values("period")["demand"], 168)
    return scales


def evaluate(test_df: pd.DataFrame, model_pred: np.ndarray, scales: dict[str, float]):
    """Score every model on EXACTLY the same rows: all predictions present, weather present."""
    d = test_df.copy()
    d["lightgbm"] = model_pred
    for name, col in BASELINE_COLUMNS.items():
        d[name] = d[col]
    models = ["lightgbm", *BASELINE_COLUMNS]
    d = d[d[[*models, "y", *WEATHER_FEATURES]].notna().all(axis=1)]
    rows = []
    for model in models:
        for resp, g in d.groupby("respondent"):
            rows.append({"model": model, "respondent": str(resp), "wape": wape(g["y"], g[model]),
                         "mase": mase(g["y"], g[model], scales[str(resp)]), "n": len(g)})
    return pd.DataFrame(rows), d


def by_horizon(d: pd.DataFrame, models: list[str], bucket: int = 24) -> pd.DataFrame:
    b = ((d["horizon"] - 1) // bucket) * bucket + 1
    return pd.DataFrame({m: (d["y"] - d[m]).abs().groupby(b).sum() / d["y"].abs().groupby(b).sum()
                         for m in models}).rename_axis("horizon_from")


def run_fold(name: str, df: pd.DataFrame, curated: pd.DataFrame, test_start, test_end,
             models_dir: str = "models", reports_dir: str = "reports", **overrides) -> pd.DataFrame:
    train_df, val_df, test_df = make_fold(df, test_start, test_end)
    categories = sorted(train_df["respondent"].unique())
    model = train(train_df, val_df, categories, **overrides)
    scores, common = evaluate(test_df, predict(model, test_df, categories),
                              region_scales(curated, before=test_start))

    Path(models_dir).mkdir(exist_ok=True)
    Path(reports_dir).mkdir(exist_ok=True)
    model.booster_.save_model(f"{models_dir}/lgbm_median_{name}.txt")
    scores.to_csv(f"{reports_dir}/lgbm_scores_{name}.csv", index=False)
    importance = pd.Series(model.booster_.feature_importance("gain"), index=MODEL_FEATURES)
    (importance / importance.sum()).sort_values(ascending=False).to_csv(f"{reports_dir}/lgbm_importance_{name}.csv")

    summary = scores.groupby("model")[["wape", "mase"]].mean().sort_values("wape").round(4)
    print(f"\n===== fold: {name} | test origins {_utc(test_start):%Y-%m-%d} -> {_utc(test_end):%Y-%m-%d} "
          f"| train rows {len(train_df):,} | best iteration {model.best_iteration_} =====")
    print(f"scored rows per model: {len(common):,} of {len(test_df):,}\n\nAverage across regions:\n{summary.to_string()}")
    print("\nWAPE by horizon bucket:\n", by_horizon(common, list(summary.index)).round(4).to_string())
    per_region = scores.pivot(index="respondent", columns="model", values="wape")
    print("\nWAPE by region (lightgbm vs operator):\n",
          per_region[["lightgbm", "operator_day_ahead"]].round(4).to_string())
    print("\nTop features by gain:\n", (importance / importance.sum()).sort_values(ascending=False).head(8).round(3).to_string())
    return scores


def default_folds(df: pd.DataFrame) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    last = df["origin"].max()
    year = last.year if last.month >= 4 else last.year - 1      # latest winter that is fully in the data
    return {"holdout": ((last - pd.Timedelta(days=180)).normalize(), last),
            "winter": (_utc(f"{year}-01-01"), _utc(f"{year}-03-31"))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and score the LightGBM forecaster")
    parser.add_argument("--features", default="data/features/training.parquet")
    parser.add_argument("--curated", default="data/curated/hourly.parquet")
    parser.add_argument("--folds", nargs="+", default=["holdout", "winter"], choices=["holdout", "winter"])
    args = parser.parse_args()

    features = pd.read_parquet(args.features)
    curated = pd.read_parquet(args.curated)
    folds = default_folds(features)
    for fold in args.folds:
        run_fold(fold, features, curated, *folds[fold])