# Grid Forecast Monitor

**How accurate, and how biased, are US grid operators' day-ahead demand forecasts, and how would you know when one quietly goes wrong?**

A one-command pipeline and dashboard that pulls hourly demand and the operators' own published day-ahead forecasts for 12 US balancing authorities from the EIA's public API, checks the data, measures forecast quality over time, and flags regions whose forecasts are drifting.

<!-- Live demo: https://grid-forecast-monitor.streamlit.app/ -->

> **Status:** the pipeline and dashboard run end to end on live data, and the dashboard is deployed on Streamlit Community Cloud. Data is refreshed on demand with one command (see [Keeping the data fresh](#keeping-the-data-fresh)).

## What I found

Data: Jan 2022 to present, 12 balancing authorities, about 1 million hourly EIA records plus hourly weather.

| Finding | Evidence |
|---|---|
| **A good-looking average can hide a bad pattern.** CISO's published forecast is wrong at certain hours of the day. | Around midday it runs ~26% below actual demand and is nearly exact at night: a 25 to 26 point spread across hours of the day. The gap is shaped like solar output, which is a hypothesis about the cause, not something this data proves. |
| **The gap has been growing for years.** | CISO's average bias drifted from about -1% (Q1 2022) to about -10% (Q2 2026). |
| **Forecast quality changes in steps.** A drift monitor can catch it. | SWPP's bias stepped from ~0% to ~+9% on 2025-05-07, climbed to ~+15% by Dec 2025, then eased. DUK had an 8-week episode (Jan 8 to Mar 5, 2026) at about -5% that then corrected itself. |
| **A cheap calibration recovers much of the error, where it is needed.** | Multiplying each forecast by the average actual/forecast ratio at the same hour over the previous 7 days (using only actuals at least 24 hours old) cut average error across the 12 regions from 3.6% to 2.7% (Apr to Oct 2026 backtest) and from 4.4% to 2.7% (Jan to Mar 2026). CISO went from 8.7% to 3.5% over the 90 days to 2026-11-18. It slightly hurts regions that were already accurate, so it is only worth applying where a region is flagged. |
| **An independent ML model did not beat the calibrated forecast.** | A LightGBM model built from public weather and demand history only scored 3.0% / 3.3% (same two windows). It beat the raw published forecast but not the calibrated one, and it was given *observed* weather, which flatters it. So I stopped chasing accuracy and built monitoring instead. |
| **A simple outlier filter silently deleted real heat-wave peaks.** | A rule that flagged demand more than 50% from its weekly median removed 7 consecutive evening hours at the peak of a 38 °C heat wave on June 24 to 25, 2025 (ISNE). Cross-checking against the operator's own forecast cut the flagged hours from 235 to about two dozen, nearly all of them genuine glitches (e.g. demand reported at several times the forecast, or near zero). |

Example status from one refresh (2026-11-18). It changes as new data arrives:

| Region | Status | Published error | Calibrated error | Why |
|---|---|---|---|---|
| CISO | ALERT | 8.7% | 3.5% | 28-day bias -9.1%; 26 pp bias spread across hours of the day |
| SWPP | ALERT | 6.4% | 5.2% | 28-day bias +5.8% |
| SOCO | ALERT | 2.4% | 2.3% | error 1.6x its usual level |
| PJM | WATCH | 3.3% | 1.7% | 8 pp bias spread across hours of the day |
| ISNE | WATCH | 2.9% | 2.0% | 28-day bias -2.8% |
| 7 others | OK | 1.4% to 3.0% | | |

## How it works

```mermaid
flowchart LR
    EIA["EIA API<br/>hourly demand + operator<br/>day-ahead forecast"] --> ING
    OM["Open-Meteo<br/>hourly weather"] --> ING
    subgraph PIPE["Refresh pipeline (python -m src.pipeline.refresh)"]
        ING["Ingest<br/>incremental + 72h lookback<br/>idempotent Parquet upserts"] --> VAL["Validate<br/>Pandera schemas<br/>bad rows quarantined"]
        VAL --> CUR["Curate<br/>complete hourly grid<br/>outlier flags, short-gap fill"]
        CUR --> ANA["Analytics<br/>calibrated forecasts<br/>rolling accuracy, drift detection"]
        ANA --> PUB["Publish<br/>3.5 MB dashboard bundle"]
    end
    PUB --> DASH["Streamlit dashboard<br/>overview, drill-down,<br/>data quality, findings"]
```

- **Ingest.** Pages through the EIA API (retries, sorted pagination, refuses partial data) and Open-Meteo. Loads are incremental and re-pull a 72-hour window so upstream revisions are picked up. Writes are idempotent upserts into partitioned Parquet, so a re-run changes nothing.
- **Validate.** Pandera schemas check types and physical ranges. Bad rows are **quarantined with the reason**, never silently used or silently dropped. A missing column is a hard failure.
- **Curate.** One complete hourly grid per region, with flags for outliers, gaps and imputed hours. The raw layer is never modified.
- **Analytics.** Calibrated forecast versions, daily and rolling accuracy and bias, hour-of-day bias profiles, peak-hour accuracy, level-shift detection, and a status per region.
- **Publish.** A small bundle (`data/published/`) plus a manifest, so the dashboard can be hosted without the raw data.
- **Status rules.** ALERT/WATCH/OK from four checks: 28-day bias (5% / 2.5%), bias *growing* by 3 / 1.5 points over 90 days (a recovering bias does not alert), error at 1.5x its usual level, and bias spread across hours of the day (15 / 8 points). The thresholds are adjustable with sliders in the dashboard.

## The dashboard

- **Overview:** league table of all regions with status and reasons, calibration gain, peak-hour error, and a data-freshness banner computed live (so it warns whenever the data has gone stale).
- **Region drill-down:** rolling bias with detected level shifts, error by forecast version, an hour-of-day heatmap, and an actual-vs-forecast chart for any window.
- **Data quality:** missing data, longest gaps, quarantined rows and freshness per region.
- **Findings:** the story above, partly generated from the live tables, ending with limitations.

## Run it locally

A fresh clone includes a small published data bundle, so the dashboard runs immediately with **no API key**:

```bash
git clone https://github.com/Soumik-17/grid-forecast-monitor.git
cd grid-forecast-monitor
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run src/dashboard/app.py
```

To refresh the data yourself, get a free key at https://www.eia.gov/opendata/ and:

```bash
echo "EIA_API_KEY=your_key_here" > .env
python -m src.pipeline.refresh      # first run backfills from 2022; later runs only fetch what is new
```

To run the tests:

```bash
pip install -r requirements-dev.txt
pytest
```

Developed and tested on Python 3.10 and 3.12.

## Keeping the data fresh

The dashboard reads a small committed bundle (`data/published/`). To update it:

```bash
python -m src.pipeline.refresh
git add data/published
git commit -m "Refresh dashboard data"
git push
```

The hosted dashboard redeploys when you push. The first run backfills everything from 2022; later runs fetch only what is new. The command exits with a non-zero code if any region's data is more than 48 hours old, and the dashboard shows a warning banner when its data is more than 2 days old. That age is computed when the page loads, so the dashboard cannot go quietly stale.

## Project layout

```
data/published/      small bundle the dashboard reads (committed)
reports/             outputs of the modeling experiment and EDA figures
src/
  ingestion/         EIA and Open-Meteo clients, Parquet storage, backfill and incremental loads
  validation/        Pandera schemas, row quarantine, data-quality reports
  processing/        curation: hourly grid, outlier flags, gap filling
  analytics/         calibration, accuracy tables, drift detection, league table
  pipeline/          one-command refresh and the dashboard bundle
  dashboard/         Streamlit app
  features/ models/ evaluation/   the modeling experiment: leak-free features, LightGBM, backtests
  eda/               exploratory plots
tests/               pytest suite
```

## Engineering notes

- **No leakage, and tests that prove it.** Features and calibrations use only information available at forecast time. Tests corrupt every value after a cutoff and assert that nothing computed for earlier times changes. I also confirmed these tests fail when a leak is deliberately introduced.
- **Honest evaluation.** Chronological splits with a purge gap, rolling-origin backtests, identical rows scored for every model, and a bias-calibrated baseline so the operator's forecast is not strawmanned.
- **Failure modes are designed in.** Atomic file writes, idempotent loads, quarantine instead of silent drops, sanitized errors that never print the API key, and a freshness check that fails loudly.
- **Offline tests for network code.** The data clients are replaced with fakes, so the full refresh (including the first-run bootstrap and an incremental top-up) is tested without touching the network.

## Limitations

- Alert thresholds are judgment calls. The dashboard sliders show how sensitive the statuses are.
- Causes are hypotheses (for example solar for CISO). The data shows that forecasts drift, not why.
- Calibration assumes actuals from at least 24 hours earlier are available when a forecast is used.
- The ML comparison used observed rather than forecast weather, with one test window per season, and was not tuned beyond a first pass.
- Refreshing is manual (one command); there is no scheduler.
- Averages weight all 12 regions equally regardless of size.
- EIA data is revised after publication, so past numbers can shift slightly between refreshes.

## Data sources

- Demand and day-ahead forecasts: [EIA Open Data API](https://www.eia.gov/opendata/) (Hourly Electric Grid Monitor, EIA-930).
- Weather: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0; please check their terms for your use).

Built by [Soumik](https://github.com/Soumik-17).
