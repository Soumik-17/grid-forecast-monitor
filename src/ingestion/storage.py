"""Partitioned Parquet storage with idempotent upserts.

Layout (Hive-style folders, one partition per respondent per month):
    <root>/respondent=CISO/year=2024/month=03/data.parquet
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Sequence

import pandas as pd

logger = logging.getLogger(__name__)

# What makes one row unique, per dataset.
EIA_KEY = ("period", "respondent", "type")
WEATHER_OBSERVED_KEY = ("period", "respondent")
WEATHER_FORECAST_KEY = ("period", "respondent", "issued_at")  # keep every forecast as issued


class ParquetStore:
    def __init__(self, root: str | Path, key: Sequence[str] = EIA_KEY):
        self.root = Path(root)
        self.key = list(key)

    def _partition_path(self, respondent: str, year: int, month: int) -> Path:
        return self.root / f"respondent={respondent}" / f"year={year}" / f"month={month:02d}" / "data.parquet"

    def upsert(self, df: pd.DataFrame, ingested_at: pd.Timestamp | None = None) -> int:
        """Merge `df` into storage. Re-running with the same data changes nothing.

        If a row with the same key already exists, the newest pull wins, which is how
        upstream revisions get picked up. Returns the number of partitions written.
        """
        if df.empty:
            return 0
        df = df.copy()
        df["ingested_at"] = ingested_at or pd.Timestamp.now(tz="UTC")
        df["_year"] = df["period"].dt.year
        df["_month"] = df["period"].dt.month

        written = 0
        for (respondent, year, month), part in df.groupby(["respondent", "_year", "_month"]):
            part = part.drop(columns=["_year", "_month"])
            path = self._partition_path(str(respondent), int(year), int(month))
            if path.exists():
                part = pd.concat([pd.read_parquet(path), part], ignore_index=True)
            part = (
                part.sort_values("ingested_at", kind="stable")
                .drop_duplicates(self.key, keep="last")
                .sort_values(self.key)
                .reset_index(drop=True)
            )
            self._atomic_write(part, path)
            written += 1
        return written

    @staticmethod
    def _atomic_write(df: pd.DataFrame, path: Path) -> None:
        """Write to a temp file then rename, so a crash never leaves a half-written file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)

    def latest_period(self, respondent: str) -> pd.Timestamp | None:
        """Most recent hour we hold for a respondent (reads only the newest partition)."""
        base = self.root / f"respondent={respondent}"
        files = sorted(base.glob("year=*/month=*/data.parquet")) if base.exists() else []
        if not files:
            return None
        return pd.read_parquet(files[-1], columns=["period"])["period"].max()

    def read(self) -> pd.DataFrame:
        """Load everything. Files are self-describing (they contain `respondent`), so we
        disable Hive partition discovery to avoid a column-name clash with the folder name.
        With DuckDB use: read_parquet('<root>/*/*/*/data.parquet', hive_partitioning=false)"""
        return pd.read_parquet(self.root, partitioning=None)