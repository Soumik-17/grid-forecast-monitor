from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Thresholds:
    bias_watch_pct: float = 2.5     # |28-day bias| at or above this -> WATCH
    bias_alert_pct: float = 5.0     # ... and at or above this -> ALERT
    shift_days: int = 90            # compare today's 28-day bias with the one this many days ago
    shift_watch_pp: float = 1.5
    shift_alert_pp: float = 3.0
    wape_ratio_alert: float = 1.5   # 28-day WAPE vs its own typical level over the prior year
    shape_watch_pp: float = 8.0     # spread of bias between the best and worst hour of the day
    shape_alert_pp: float = 15.0


def detect_level_shifts(bias: pd.Series, window: int = 56, min_shift_pp: float = 4.0) -> pd.DataFrame:
    """Find dates where the daily bias steps to a new level.

    For each day, compare the mean bias over the next `window` days with the mean over the
    previous `window` days. Keep the largest steps of at least `min_shift_pp`, at most one per
    `window` days. Gradual drift produces no step; an abrupt regime change does.
    """
    b = bias.sort_index().asfreq("D")
    need = int(window * 0.6)
    after = b[::-1].rolling(window, min_periods=need).mean()[::-1]          # mean of b[t .. t+window-1]
    before = b.shift(1).rolling(window, min_periods=need).mean()            # mean of b[t-window .. t-1]
    step = (after - before).dropna()
    picked: list[pd.Timestamp] = []
    for date in step.abs().sort_values(ascending=False).index:
        if abs(step[date]) < min_shift_pp:
            break
        if all(abs((date - p).days) >= window for p in picked):
            picked.append(date)
    rows = [{"date": d, "step_pp": float(step[d]), "before_pp": float(before[d]), "after_pp": float(after[d])}
            for d in sorted(picked)]
    return pd.DataFrame(rows, columns=["date", "step_pp", "before_pp", "after_pp"])


def status_table(rolling: pd.DataFrame, shape_gap: pd.Series, t: Thresholds = Thresholds()) -> pd.DataFrame:
    """OK / WATCH / ALERT per region for the raw operator forecast, with the reasons spelled out."""
    rows = []
    for resp, g in rolling[rolling["model"] == "raw"].groupby("respondent"):
        g = g.dropna(subset=["wape", "bias_pct"]).sort_values("date").set_index("date")
        if g.empty:
            continue
        now = g.index.max()
        bias, wape = float(g.loc[now, "bias_pct"]), float(g.loc[now, "wape"])
        cutoff = now - pd.Timedelta(days=t.shift_days)
        past = g[g.index <= cutoff]
        then = float(past["bias_pct"].iloc[-1]) if len(past) else np.nan
        shift = bias - then                                   # signed change, for display
        growth = abs(bias) - abs(then)                        # how much WORSE the bias got (negative = recovering)
        base = g.loc[(g.index <= cutoff) & (g.index > cutoff - pd.Timedelta(days=365)), "wape"]
        ratio = wape / float(base.median()) if len(base) >= 30 else np.nan
        gap = float(shape_gap.get(str(resp), np.nan))

        alert, watch = [], []
        if abs(bias) >= t.bias_alert_pct:
            alert.append(f"28-day bias {bias:+.1f}%")
        elif abs(bias) >= t.bias_watch_pct:
            watch.append(f"28-day bias {bias:+.1f}%")
        if np.isfinite(growth):                               # only a bias that is GROWING is a warning sign
            if growth >= t.shift_alert_pp:
                alert.append(f"bias grew {growth:+.1f} pp in {t.shift_days} days")
            elif growth >= t.shift_watch_pp:
                watch.append(f"bias grew {growth:+.1f} pp in {t.shift_days} days")
        if np.isfinite(ratio) and ratio >= t.wape_ratio_alert:
            alert.append(f"error {ratio:.1f}x its usual level")
        if np.isfinite(gap):
            if gap >= t.shape_alert_pp:
                alert.append(f"{gap:.0f} pp bias spread across hours of the day")
            elif gap >= t.shape_watch_pp:
                watch.append(f"{gap:.0f} pp bias spread across hours of the day")

        status = "ALERT" if alert else "WATCH" if watch else "OK"
        rows.append({"respondent": str(resp), "status": status, "reasons": "; ".join(alert + watch),
                     "bias_pct": bias, "bias_shift_pp": shift, "bias_growth_pp": growth, "wape": wape, "wape_vs_usual": ratio,
                     "shape_gap_pp": gap, "as_of": now})
    return pd.DataFrame(rows)
