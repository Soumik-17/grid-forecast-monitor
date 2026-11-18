"""Grid Forecast Monitor: how accurate, and how biased, are grid operators' day-ahead demand forecasts?

    python -m src.analytics.build          # builds the tables this app reads
    streamlit run src/dashboard/app.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))          # lets `streamlit run` find the `src` package

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.analytics.drift import Thresholds, status_table  # noqa: E402

def _data_dir() -> Path:
    """Where the tables live: $ANALYTICS_DIR, else a local build, else the committed bundle."""
    env = os.getenv("ANALYTICS_DIR")
    if env:
        return Path(env)
    for name in ("analytics", "published"):
        if (ROOT / "data" / name / "league.parquet").exists():
            return ROOT / "data" / name
    return ROOT / "data" / "analytics"

DATA = _data_dir()

STATUS_COLORS = {"ALERT": "#d62728", "WATCH": "#ff7f0e", "OK": "#2ca02c"}
MODEL_LABELS = {"raw": "Published forecast", "scaled": "Scaled by last week's error",
                "hourly": "Calibrated by hour of day"}

st.set_page_config(page_title="Grid Forecast Monitor", layout="wide")


def _fit_width() -> dict:
    """Make tables and charts span the page on any Streamlit version.

    New versions default to full width and deprecate `use_container_width`; older versions
    (the only ones that run on Python 3.10) need it set explicitly."""
    import inspect
    param = inspect.signature(st.dataframe).parameters.get("use_container_width")
    return {"use_container_width": True} if param is not None and param.default is not None else {}


FIT = _fit_width()


@st.cache_data(show_spinner=False)
def _read(path: str, modified: float, filters=None) -> pd.DataFrame:
    df = pd.read_parquet(path, filters=filters)
    for col in df.columns:                       # charts want timezone-free timestamps
        if isinstance(df[col].dtype, pd.DatetimeTZDtype):
            df[col] = df[col].dt.tz_localize(None)
    return df


def load(name: str, filters=None) -> pd.DataFrame:
    """Read an analytics table. The file's modified time is part of the cache key, so a
    fresh `python -m src.analytics.build` shows up without restarting the app."""
    path = DATA / f"{name}.parquet"
    return _read(str(path), path.stat().st_mtime, filters)

def hours_since(ts: pd.Timestamp) -> float:
    """Age of a (timezone-free, UTC) timestamp right now. Computed live, not at build time, so the
    dashboard still warns if the scheduled refresh silently stops."""
    return (pd.Timestamp.now(tz="UTC").tz_localize(None) - ts).total_seconds() / 3600

def style_status(df: pd.DataFrame, formats: dict):
    return (df.style.format(formats, na_rep="-")
            .map(lambda v: f"background-color: {STATUS_COLORS.get(v, 'white')}; color: white; font-weight: 600",
                 subset=["Status"]))


# --------------------------------------------------------------------------- overview
def overview() -> None:
    league, rolling = load("league"), load("rolling_accuracy")
    status, quality = load("status"), load("data_quality")
    st.header("Which regions' day-ahead forecasts can be trusted?")
    st.caption("Accuracy of the grid operators' own published day-ahead demand forecasts (EIA-930 data), "
               "last 90 days. WAPE = total absolute error as a share of total demand.")

    lag_days = hours_since(quality["latest_demand"].min()) / 24
    if lag_days > 2:
        st.warning(f"Data is {lag_days:.0f} days old (latest reading "
                   f"{quality['latest_demand'].max():%Y-%m-%d %H:%M} UTC). Run the refresh pipeline.")

    defaults = Thresholds()
    with st.expander("Adjust alert thresholds (WATCH is set proportionally lower)"):
        c1, c2, c3, c4 = st.columns(4)
        bias = c1.slider("ALERT if |28-day bias| is at least (%)", 1.0, 15.0, defaults.bias_alert_pct, 0.5)
        shape = c2.slider("ALERT if bias spread across hours is at least (pp)", 5.0, 40.0, defaults.shape_alert_pp, 1.0)
        shift = c3.slider("ALERT if bias grew at least (pp in 90 days)", 1.0, 10.0, defaults.shift_alert_pp, 0.5)
        ratio = c4.slider("ALERT if error is at least (x its usual level)", 1.2, 50.0, defaults.wape_ratio_alert, 0.1)
    t = Thresholds(bias_alert_pct=bias, bias_watch_pct=bias * defaults.bias_watch_pct / defaults.bias_alert_pct,
                   shape_alert_pp=shape, shape_watch_pp=shape * defaults.shape_watch_pp / defaults.shape_alert_pp,
                   shift_alert_pp=shift, shift_watch_pp=shift * defaults.shift_watch_pp / defaults.shift_alert_pp,
                   wape_ratio_alert=ratio)
    live = status_table(rolling, status.set_index("respondent")["shape_gap_pp"], t)[["respondent", "status", "reasons"]]
    table = league.drop(columns=["status", "reasons"]).merge(live, on="respondent", how="left")
    order = {"ALERT": 0, "WATCH": 1, "OK": 2}
    table = table.sort_values(["status", "wape_raw"], key=lambda s: s.map(order) if s.name == "status" else -s)

    counts = table["status"].value_counts()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("ALERT", int(counts.get("ALERT", 0)))
    k2.metric("WATCH", int(counts.get("WATCH", 0)))
    k3.metric("OK", int(counts.get("OK", 0)))
    k4.metric("Average error, published forecast", f"{100 * table['wape_raw'].mean():.1f}%")

    show = pd.DataFrame({
        "Region": table["respondent"], "Status": table["status"],
        "Published error %": 100 * table["wape_raw"], "Calibrated error %": 100 * table["wape_hourly"],
        "Calibration gain %": table["gain_hourly_pct"], "Bias %": table["bias_raw_pct"],
        "Peak-hour error %": 100 * table["peak_wape_raw"], "Why": table["reasons"]})
    st.dataframe(style_status(show, {c: "{:.1f}" for c in show.columns if c.endswith("%")}),
                 hide_index=True, **FIT)
    st.caption("Bias = forecast minus actual, as % of actual (negative = under-forecast). "
               "Calibrated error uses only actuals at least 24 hours old. A negative gain means calibration "
               "made a healthy forecast slightly worse, so it is only worth applying where a region is flagged.")

    long = pd.concat([pd.DataFrame({"Region": table["respondent"], "Forecast": "Published", "Error %": 100 * table["wape_raw"]}),
                      pd.DataFrame({"Region": table["respondent"], "Forecast": "Calibrated", "Error %": 100 * table["wape_hourly"]})])
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        x=alt.X("Region:N", sort=list(table["respondent"])), y="Error %:Q", xOffset="Forecast:N",
        color=alt.Color("Forecast:N", scale=alt.Scale(range=["#7f7f7f", "#1f77b4"])),
        tooltip=["Region", "Forecast", alt.Tooltip("Error %:Q", format=".1f")]).properties(height=300),
        **FIT)


# --------------------------------------------------------------------------- region drill-down
def region_page() -> None:
    league = load("league")
    st.header("Region drill-down")
    region = st.selectbox("Region", list(league["respondent"]))
    row = league.set_index("respondent").loc[region]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Published error (90d)", f"{100 * row['wape_raw']:.1f}%")
    c2.metric("After calibration", f"{100 * row['wape_hourly']:.1f}%", f"{-row['gain_hourly_pct']:.0f}%", delta_color="inverse")
    c3.metric("Bias (90d)", f"{row['bias_raw_pct']:+.1f}%")
    c4.metric("Status", row["status"])
    if row["reasons"]:
        st.info(row["reasons"])

    roll = load("rolling_accuracy", filters=[("respondent", "==", region)])
    shifts = load("level_shifts")
    shifts = shifts[shifts["respondent"] == region]

    st.subheader("Is the forecast drifting? (rolling 28-day bias)")
    raw = roll[roll["model"] == "raw"]
    line = alt.Chart(raw).mark_line(color="#d62728").encode(
        x=alt.X("date:T", title=None), y=alt.Y("bias_pct:Q", title="Bias %"),
        tooltip=[alt.Tooltip("date:T"), alt.Tooltip("bias_pct:Q", format=".1f")])
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="gray").encode(y="y:Q")
    layers = line + zero
    if len(shifts):
        layers += alt.Chart(shifts).mark_rule(strokeDash=[5, 4], color="black").encode(
            x="date:T", tooltip=[alt.Tooltip("date:T"), alt.Tooltip("step_pp:Q", format="+.1f", title="step (pp)")])
    st.altair_chart(layers.properties(height=260), **FIT)
    st.caption("Dashed lines mark detected level shifts: dates where the bias stepped to a new level.")

    st.subheader("Error by forecast version (rolling 28-day WAPE)")
    st.altair_chart(alt.Chart(roll.assign(Version=roll["model"].map(MODEL_LABELS))).mark_line().encode(
        x=alt.X("date:T", title=None), y=alt.Y("wape:Q", title="WAPE", axis=alt.Axis(format="%")),
        color=alt.Color("Version:N", scale=alt.Scale(range=["#7f7f7f", "#ff7f0e", "#1f77b4"])),
        tooltip=["Version", alt.Tooltip("date:T"), alt.Tooltip("wape:Q", format=".1%")]).properties(height=260),
        **FIT)

    st.subheader("When in the day is the forecast wrong? (bias by local hour and quarter)")
    heat = load("hourly_bias", filters=[("respondent", "==", region)])
    heat = heat[heat["hours"] >= 10]            # hide near-empty cells (e.g. a partial quarter at the data's edge)
    limit = max(10.0, float(heat["bias_pct"].abs().quantile(0.98)))
    st.altair_chart(alt.Chart(heat).mark_rect().encode(
        x=alt.X("quarter:O", title=None), y=alt.Y("local_hour:O", title="Local hour", sort="descending"),
        color=alt.Color("bias_pct:Q", title="Bias %", scale=alt.Scale(scheme="redblue", domain=[-limit, limit])),
        tooltip=["quarter", "local_hour", alt.Tooltip("bias_pct:Q", format="+.1f")]).properties(height=380),
        **FIT)
    st.caption("Red = the forecast was below actual demand (under-forecast); blue = above it (over-forecast). "
               "A band that appears in some hours only (for example midday) cannot be fixed by one overall scale factor.")

    st.subheader("A closer look: actual vs forecast")
    hourly = load("hourly_forecasts", filters=[("respondent", "==", region)])
    last = hourly["period"].max().normalize()
    end = st.date_input("Ending on", value=last.date(), min_value=hourly["period"].min().date(), max_value=last.date())
    days = st.slider("Days to show", 2, 21, 7)
    stop = pd.Timestamp(end) + pd.Timedelta(days=1)
    window = hourly[(hourly["period"] >= stop - pd.Timedelta(days=days)) & (hourly["period"] < stop)]
    long = window.melt(id_vars="period", value_vars=["demand", "operator_forecast", "forecast_hourly"],
                       var_name="series", value_name="MWh").dropna()
    long["series"] = long["series"].map({"demand": "Actual demand", "operator_forecast": "Published forecast",
                                         "forecast_hourly": "Calibrated forecast"})
    st.altair_chart(alt.Chart(long).mark_line().encode(
        x=alt.X("period:T", title="UTC"), y=alt.Y("MWh:Q", scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", scale=alt.Scale(range=["#000000", "#d62728", "#1f77b4"])),
        tooltip=["series", alt.Tooltip("period:T"), alt.Tooltip("MWh:Q", format=",.0f")]).properties(height=300),
        **FIT)


# --------------------------------------------------------------------------- data quality
def quality_page() -> None:
    q = load("data_quality")
    st.header("Data quality")
    st.caption("Every number on this dashboard is only as good as the data behind it. Bad rows are quarantined, "
               "not silently used; short gaps are interpolated; long gaps are left empty.")
    show = pd.DataFrame({
        "Region": q["respondent"], "Hours": q["hours"], "Missing demand %": q["missing_demand_pct"],
        "Missing forecast %": q["missing_forecast_pct"], "Longest gap (h)": q["longest_gap_hours"],
        "Quarantined rows": q["quarantined_rows"], "Outlier hours": q["outlier_hours"],
        "Imputed hours": q["imputed_hours"], "Hours since last reading": q["lag_hours"]})
    st.dataframe(show.style.format({"Missing demand %": "{:.2f}", "Missing forecast %": "{:.2f}",
                                    "Hours since last reading": q["latest_demand"].map(hours_since), "Hours": "{:,}"}),
                 hide_index=True, **FIT)
    st.altair_chart(alt.Chart(show).mark_bar().encode(
        x=alt.X("Region:N", sort="-y"), y="Missing demand %:Q",
        tooltip=["Region", alt.Tooltip("Missing demand %:Q", format=".2f"), "Longest gap (h)"]).properties(
        height=260, title="Missing demand by region"), **FIT)


# --------------------------------------------------------------------------- findings
def findings_page() -> None:
    league, shifts, status = load("league"), load("level_shifts"), load("status")
    st.header("Findings")
    st.markdown(
        "**Question.** Utilities and traders lean on the grid operators' day-ahead demand forecasts. "
        "Can they be trusted, and does their quality change over time?\n\n"
        "**Data.** Hourly actual demand and the operator's published day-ahead forecast for 12 US balancing "
        "authorities from the EIA's public API, January 2022 to today.")

    st.subheader("1. A good-looking average can hide a bad pattern")
    worst = status.sort_values("shape_gap_pp", ascending=False).iloc[0]
    st.markdown(f"The published forecast for **{worst['respondent']}** is off by **{worst['shape_gap_pp']:.0f} percentage "
                "points** between its best and worst hour of the day. See its heatmap on the drill-down page: the "
                "gap is concentrated at midday and shaped like solar output. That resemblance is a hypothesis about "
                "the cause, not something this data proves. A single overall correction made it worse; correcting "
                "by hour of day fixed most of it.")

    st.subheader("2. Forecast quality changes in steps, and a monitor can catch it")
    if len(shifts):
        st.dataframe(shifts.assign(date=shifts["date"].dt.date)[["respondent", "date", "before_pp", "after_pp", "step_pp"]]
                     .rename(columns={"respondent": "Region", "date": "Date", "before_pp": "Bias before (pp)",
                                      "after_pp": "Bias after (pp)", "step_pp": "Step (pp)"})
                     .style.format({"Bias before (pp)": "{:+.1f}", "Bias after (pp)": "{:+.1f}", "Step (pp)": "{:+.1f}"}),
                     hide_index=True, **FIT)
    else:
        st.write("No level shifts detected.")
    st.caption("Level shifts: dates where the average bias over the following 8 weeks differs from the previous 8 "
               "weeks by at least 4 percentage points.")

    st.subheader("3. A cheap calibration recovers much of the error, where it is needed")
    gain = league[["respondent", "wape_raw", "wape_hourly", "gain_hourly_pct"]].sort_values("gain_hourly_pct", ascending=False)
    st.dataframe(pd.DataFrame({"Region": gain["respondent"], "Published error %": 100 * gain["wape_raw"],
                               "Calibrated error %": 100 * gain["wape_hourly"], "Gain %": gain["gain_hourly_pct"]})
                 .style.format({"Published error %": "{:.1f}", "Calibrated error %": "{:.1f}", "Gain %": "{:+.0f}"}),
                 hide_index=True, **FIT)
    st.caption("Calibration multiplies the forecast by the average actual/forecast ratio at the same hour over the "
               "previous 7 days, using only actuals at least 24 hours old. It helps drifting forecasts and slightly "
               "hurts healthy ones.")

    st.subheader("4. An independent ML model did not beat the calibrated forecast")
    st.markdown(
        "I built a LightGBM model from public weather and demand history only. Average error across the 12 regions:")
    st.table(pd.DataFrame({"Holdout (Apr-Oct 2026)": ["3.03%", "3.64%", "3.24%", "2.73%"],
                           "Winter (Jan-Mar 2026)": ["3.34%", "4.39%", "3.47%", "2.73%"]},
                          index=["LightGBM (independent model)", "Published operator forecast",
                                 "Operator, scaled by last week's error", "Operator, calibrated by hour of day"]))
    st.markdown("The model beat the raw published forecast, but not the calibrated one, and it was given *observed* "
                "weather, which flatters it. Rather than chase more accuracy, the project pivoted to monitoring "
                "forecast quality.")

    st.subheader("Limitations")
    st.markdown(
        "- Alert thresholds are judgment calls; the sliders on the overview page show how sensitive the statuses are.\n"
        "- Calibration assumes actuals from at least 24 hours earlier are available when the forecast is used.\n"
        "- Causes (such as solar for CISO) are hypotheses; the data shows *that* forecasts drift, not *why*.\n"
        "- The ML comparison used observed, not forecast, weather and one test window per season.\n"
        "- Regions are weighted equally in averages, regardless of size.")


PAGES = {"Overview": overview, "Region drill-down": region_page, "Data quality": quality_page, "Findings": findings_page}

if not (DATA / "league.parquet").exists():
    st.error(f"No analytics tables found in {DATA}. Run `python -m src.analytics.build` first.")
else:
    page = st.sidebar.radio("Page", list(PAGES))
    st.sidebar.caption("Grid Forecast Monitor")
    manifest = DATA / "manifest.json"
    if manifest.exists():
        st.sidebar.caption(f"Pipeline last ran: {json.loads(manifest.read_text())['built_at'][:16].replace('T', ' ')} UTC")
    PAGES[page]()