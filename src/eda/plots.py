"""EDA figures. Each function takes the curated table and returns a matplotlib Figure.

    python -m src.eda.plots            # writes PNGs to reports/figures/
or import the functions in a notebook and call them one at a time.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import pandas as pd

from ..ingestion.config import BA_TIMEZONES


def _local(curated: pd.DataFrame, respondent: str) -> pd.DataFrame:
    g = curated[curated["respondent"] == respondent].copy()
    local = g["period"].dt.tz_convert(BA_TIMEZONES.get(respondent, "UTC"))
    g["hour"], g["is_weekend"] = local.dt.hour, local.dt.dayofweek >= 5
    return g


def plot_daily_profile(curated: pd.DataFrame, respondent: str) -> plt.Figure:
    """Average demand by local hour of day, weekday vs weekend."""
    g = _local(curated, respondent)
    prof = g.groupby(["is_weekend", "hour"])["demand"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(prof.index, prof[False], label="weekday")
    ax.plot(prof.index, prof[True], label="weekend")
    ax.set(title=f"{respondent}: average demand by local hour", xlabel="local hour", ylabel="MWh")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_temperature_response(curated: pd.DataFrame, respondent: str, bins: int = 25) -> plt.Figure:
    """Median demand per temperature bin. A U or J shape means both heat and cold drive load."""
    g = curated[curated["respondent"] == respondent].dropna(subset=["demand", "temperature_2m"])
    g = g.assign(temp_bin=pd.cut(g["temperature_2m"], bins))
    curve = g.groupby("temp_bin", observed=True).agg(temp=("temperature_2m", "mean"),
                                                     median=("demand", "median"),
                                                     p10=("demand", lambda s: s.quantile(0.1)),
                                                     p90=("demand", lambda s: s.quantile(0.9)))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.fill_between(curve["temp"], curve["p10"], curve["p90"], alpha=0.25, label="P10-P90")
    ax.plot(curve["temp"], curve["median"], label="median")
    ax.set(title=f"{respondent}: demand vs temperature", xlabel="temperature (C)", ylabel="MWh")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_missingness(curated: pd.DataFrame) -> plt.Figure:
    """Share of hours with no usable demand, per respondent per month."""
    m = curated.assign(month=curated["period"].dt.tz_localize(None).dt.to_period("M").astype(str),
                       missing=curated["demand"].isna())
    pivot = m.pivot_table(index="respondent", columns="month", values="missing", aggfunc="mean") * 100
    fig, ax = plt.subplots(figsize=(max(7, 0.3 * pivot.shape[1]), 0.5 * len(pivot) + 2))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="Reds", vmin=0, vmax=max(5, float(pivot.max().max())))
    ax.set_yticks(range(len(pivot)), pivot.index)
    step = max(1, pivot.shape[1] // 12)
    ax.set_xticks(range(0, pivot.shape[1], step), pivot.columns[::step], rotation=45, ha="right")
    ax.set_title("% of hours with missing demand")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig


def plot_baseline_scores(scores: pd.DataFrame) -> plt.Figure:
    """Mean WAPE per baseline model (lower is better)."""
    avg = scores.groupby("model")["wape"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(avg.index, avg.to_numpy() * 100)
    ax.invert_yaxis()
    ax.set(title="Baseline accuracy (WAPE, lower is better)", xlabel="WAPE %")
    fig.tight_layout()
    return fig


def generate_all(curated: pd.DataFrame, out_dir: str | Path = "reports/figures",
                 scores: pd.DataFrame | None = None) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    figs = {"missingness": plot_missingness(curated)}
    for resp in curated["respondent"].unique():
        figs[f"daily_profile_{resp}"] = plot_daily_profile(curated, resp)
        figs[f"temperature_response_{resp}"] = plot_temperature_response(curated, resp)
    if scores is not None:
        figs["baseline_scores"] = plot_baseline_scores(scores)
    paths = []
    for name, fig in figs.items():
        path = out / f"{name}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        paths.append(path)
    return paths


if __name__ == "__main__":
    curated = pd.read_parquet("data/curated/hourly.parquet")
    scores_path = Path("reports/baseline_scores.csv")
    scores = pd.read_csv(scores_path) if scores_path.exists() else None
    for p in generate_all(curated, scores=scores):
        print("wrote", p)