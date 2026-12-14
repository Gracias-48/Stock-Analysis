"""Local on-disk OHLCV cache for backtests wrapping idx_scanner's Yahoo batch fetcher."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from idx_scanner import download_idx_frames

log = logging.getLogger("backtest.cache")

WIB = timezone(timedelta(hours=7), name="WIB")
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = BASE_DIR / ".cache" / "backtest_ohlcv"


def _is_fresh_today(path: Path, now_dt: datetime | None = None) -> bool:
    if not path.exists() or not path.is_file():
        return False
    now = now_dt or datetime.now(WIB)
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=WIB)
    return mtime.date() == now.date()


def load_cached_frames(
    tickers: list[str],
    period: str = "5y",
    cache_dir: Path | None = None,
    refresh: bool = False,
    fetcher: Callable[[list[str], str], dict[str, pd.DataFrame]] = download_idx_frames,
    now_dt: datetime | None = None,
) -> dict[str, pd.DataFrame]:
    """Load daily OHLCV DataFrames from local disk cache, fetching missing/stale tickers in batch."""
    clean_tickers = [t.strip().upper().removesuffix(".JK") for t in tickers if t.strip()]
    target_dir = (cache_dir or DEFAULT_CACHE_DIR) / period
    target_dir.mkdir(parents=True, exist_ok=True)

    frames: dict[str, pd.DataFrame] = {}
    to_fetch: list[str] = []

    for t in clean_tickers:
        csv_path = target_dir / f"{t}.csv"
        if not refresh and _is_fresh_today(csv_path, now_dt=now_dt):
            try:
                df = pd.read_csv(csv_path)
                if not df.empty:
                    if "Date" in df.columns:
                        df["Date"] = df["Date"].astype(str).str[:10]
                    frames[t] = df
                    continue
            except Exception as exc:  # noqa: BLE001
                log.warning("Failed reading cache for %s: %s", t, exc)
        to_fetch.append(t)

    if to_fetch:
        log.info("Fetching %d tickers (%s) from Yahoo Finance into %s...", len(to_fetch), period, target_dir)
        fetched = fetcher(to_fetch, period)
        for t in to_fetch:
            df = fetched.get(t)
            if df is None or df.empty:
                frames[t] = pd.DataFrame()
                continue
            norm_df = df.copy()
            if "Date" not in norm_df.columns:
                idx = norm_df.index
                norm_df = norm_df.reset_index()
                if "Date" not in norm_df.columns and len(norm_df.columns) > 0:
                    first_col = norm_df.columns[0]
                    norm_df = norm_df.rename(columns={first_col: "Date"})
                if hasattr(idx, "strftime"):
                    norm_df["Date"] = idx.strftime("%Y-%m-%d")
            norm_df["Date"] = pd.to_datetime(norm_df["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
            norm_df = norm_df.dropna(subset=["Date"])
            cols = [c for c in ("Date", "Open", "High", "Low", "Close", "Volume") if c in norm_df.columns]
            norm_df = norm_df[cols]
            try:
                norm_df.to_csv(target_dir / f"{t}.csv", index=False)
            except Exception as exc:  # noqa: BLE001
                log.warning("Could not write cache CSV for %s: %s", t, exc)
            frames[t] = norm_df

    return frames
