from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def publish_bundle(analytics_dir: str | Path, out_dir: str | Path, hourly_days: int = 60,
                   built_at: pd.Timestamp | None = None) -> dict:
    src, out = Path(analytics_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.parquet"):
        old.unlink()                                   # never leave a stale table behind
    for path in sorted(src.glob("*.parquet")):
        table = pd.read_parquet(path)
        if path.stem == "hourly_forecasts":
            table = table[table["period"] > table["period"].max() - pd.Timedelta(days=hourly_days)]
        table.to_parquet(out / path.name, index=False)

    quality = pd.read_parquet(out / "data_quality.parquet")
    built_at = built_at if built_at is not None else pd.Timestamp.now(tz="UTC")
    manifest = {"built_at": built_at.isoformat(),
                "latest_demand": quality["latest_demand"].max().isoformat(),
                "regions": int(len(quality)), "hourly_days": hourly_days}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest