from __future__ import annotations

import numpy as np
import pandas as pd

from src.ingestion.weather_client import HOURLY_VARIABLES

# Index positions (hours from start) of the glitches injected into CISO.
GAP_SHORT = (100, 101)          # 2 missing hours  -> should be interpolated
GAP_LONG = tuple(range(300, 310))  # 10 missing hours -> should stay missing
NEGATIVE_AT = 200               # demand = -50 -> quarantined
SPIKE_AT = 400                  # demand x5 -> flagged as outlier
BAD_TEMP_AT = 500               # temperature 99C -> quarantined


def make_raw(respondents=("CISO", "PJM"), days=60, start="2024-01-01", seed=0, glitches=True):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=24 * days, freq="h", tz="UTC")
    eia_rows, wx_rows = [], []
    stamp = pd.Timestamp("2024-06-01", tz="UTC")
    for k, resp in enumerate(respondents):
        hour, dow = idx.hour.to_numpy(), idx.dayofweek.to_numpy()
        temp = 14 + 6 * np.sin(2 * np.pi * (hour - 15) / 24) + rng.normal(0, 1.5, len(idx))
        base = 20000 * (1 + k)
        demand = (base * (1 + 0.25 * np.sin(2 * np.pi * (hour - 14) / 24)) * np.where(dow >= 5, 0.9, 1.0)
                  + 60 * (temp - 18) ** 2 + rng.normal(0, 150, len(idx)))
        op_forecast = demand + rng.normal(0, 250, len(idx))   # operator forecast = truth + small error

        d = pd.DataFrame({"period": idx, "respondent": resp, "type": "D", "value": demand})
        df_ = pd.DataFrame({"period": idx, "respondent": resp, "type": "DF", "value": op_forecast})
        w = pd.DataFrame({"period": idx, "respondent": resp, "temperature_2m": temp,
                          "apparent_temperature": temp, "relative_humidity_2m": 50.0,
                          "wind_speed_10m": 3.0, "cloud_cover": 40.0,
                          "shortwave_radiation": np.clip(600 * np.sin(np.pi * (hour - 6) / 12), 0, None)})
        if glitches and resp == "CISO":
            d.loc[NEGATIVE_AT, "value"] = -50.0
            d.loc[SPIKE_AT, "value"] = d.loc[SPIKE_AT, "value"] * 5
            w.loc[BAD_TEMP_AT, "temperature_2m"] = 99.0
            d = d.drop(index=[*GAP_SHORT, *GAP_LONG]).reset_index(drop=True)
        eia_rows += [d, df_]
        wx_rows.append(w)

    eia = pd.concat(eia_rows, ignore_index=True)
    wx = pd.concat(wx_rows, ignore_index=True)
    eia["ingested_at"] = stamp
    wx["ingested_at"] = stamp
    return eia, wx[["period", "respondent", *HOURLY_VARIABLES, "ingested_at"]]