"""Row-level validation with quarantine, plus dataset-level quality reports."""
from __future__ import annotations

import logging

import pandas as pd
import pandera.pandas as pa

logger = logging.getLogger(__name__)


def validate_and_quarantine(df: pd.DataFrame, schema: pa.DataFrameSchema,
                            name: str = "dataset") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split `df` into (valid rows, quarantined rows).

    Bad rows are set aside with a `failed_checks` column explaining why, instead of
    crashing the pipeline or silently flowing downstream. Structural problems
    (a missing column, say) can't be pinned on individual rows, so those still raise.
    """
    df = df.reset_index(drop=True)
    try:
        return schema.validate(df, lazy=True), df.iloc[0:0].assign(failed_checks=pd.Series(dtype="string"))
    except pa.errors.SchemaErrors as err:
        failures = err.failure_cases
        if failures["index"].isna().any():
            raise  # structural failure: no row to blame
        reasons = failures.groupby("index")["check"].agg(lambda s: ";".join(sorted(set(map(str, s)))))
        bad_idx = reasons.index.astype(int)
        bad = df.loc[bad_idx].assign(failed_checks=reasons.to_numpy())
        good = schema.validate(df.drop(index=bad_idx), lazy=True)
        logger.warning("%s: quarantined %d of %d rows (%s)", name, len(bad), len(df),
                       ", ".join(sorted(set(";".join(reasons).split(";")))))
        return good, bad


def completeness(df: pd.DataFrame, keys=("respondent", "type"), value_col: str = "value") -> pd.DataFrame:
    """Per series: span, how many hours are missing, and the longest run of missing hours."""
    keys = list(keys)
    rows = []
    for key, g in df.dropna(subset=[value_col]).groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        p = g["period"].sort_values()
        expected = int((p.iloc[-1] - p.iloc[0]) / pd.Timedelta(hours=1)) + 1
        gaps = p.diff().dt.total_seconds().div(3600).sub(1)
        rows.append({
            **dict(zip(keys, key)),
            "first": p.iloc[0], "last": p.iloc[-1],
            "expected_hours": expected, "present_hours": len(p),
            "missing_pct": round(100 * (1 - len(p) / expected), 3),
            "longest_gap_hours": int(gaps.max()) if len(p) > 1 else 0,
        })
    return pd.DataFrame(rows)


def staleness(df: pd.DataFrame, now: pd.Timestamp | None = None, max_lag_hours: int = 48,
              value_col: str = "value") -> pd.DataFrame:
    """Flag respondents whose latest observation is older than `max_lag_hours`."""
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    latest = df.dropna(subset=[value_col]).groupby("respondent")["period"].max().rename("latest").reset_index()
    latest["lag_hours"] = ((now - latest["latest"]).dt.total_seconds() / 3600).round(1)
    latest["stale"] = latest["lag_hours"] > max_lag_hours
    return latest