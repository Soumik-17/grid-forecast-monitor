import numpy as np
import pandas as pd

from src.analytics.drift import status_table


def rolling_for(region, bias_values):
    dates = pd.date_range("2025-01-01", periods=len(bias_values), freq="D")
    return pd.DataFrame({"respondent": region, "model": "raw", "date": dates, "wape": 0.03, "bias_pct": bias_values})


def test_a_recovering_bias_does_not_alert_but_a_growing_one_does():
    n = 400
    recovering = np.concatenate([np.full(n - 90, 8.3), np.linspace(8.3, 3.7, 90)])   # the SWPP pattern: +8.3% -> +3.7%
    growing = np.concatenate([np.full(n - 90, 0.5), np.linspace(0.5, 4.0, 90)])      # below the bias limit, but rising fast
    table = pd.concat([rolling_for("RECOVERING", recovering), rolling_for("GROWING", growing)])
    s = status_table(table, pd.Series({"RECOVERING": 1.0, "GROWING": 1.0})).set_index("respondent")
    assert s.loc["RECOVERING", "status"] == "WATCH"            # still biased (+3.7%), but getting better
    assert "grew" not in s.loc["RECOVERING", "reasons"] and s.loc["RECOVERING", "bias_growth_pp"] < 0
    assert s.loc["GROWING", "status"] == "ALERT" and "bias grew +3.5 pp" in s.loc["GROWING", "reasons"]
    assert s.loc["GROWING", "bias_shift_pp"] == s.loc["GROWING", "bias_growth_pp"]     # same direction: growth equals the signed change


def test_a_bias_that_flips_sign_counts_by_size_not_direction():
    n = 400
    flipped = np.concatenate([np.full(n - 90, -1.0), np.linspace(-1.0, 5.5, 90)])      # from -1% to +5.5%: bigger, opposite sign
    s = status_table(rolling_for("FLIP", flipped), pd.Series({"FLIP": 1.0})).set_index("respondent")
    assert s.loc["FLIP", "status"] == "ALERT" and "bias grew +4.5 pp" in s.loc["FLIP", "reasons"]