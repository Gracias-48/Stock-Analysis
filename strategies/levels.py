"""Vectorized, strictly causal price-level and indicator helpers for IDX strategies.

No-lookahead contract:
- Every rolling/pivot calculation uses only bars at indices ``<= T`` when producing
  values for bar ``T``.
- Confirmed ``N``-bar swing highs/lows centered at bar ``p`` only appear on bar
  ``c = p + N`` once all ``N`` right-hand confirmation bars have closed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def clean_ohlcv(df: pd.DataFrame | None) -> pd.DataFrame:
    """Return a chronologically ordered numeric OHLCV DataFrame with valid bars only."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    out = df.copy()
    if "Close" not in out.columns:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    if "Date" in out.columns:
        dt = pd.to_datetime(out["Date"], errors="coerce")
        if dt.notna().all() and not dt.is_monotonic_increasing:
            out = out.assign(_sort_dt=dt).sort_values("_sort_dt").drop(columns=["_sort_dt"])
    elif isinstance(out.index, pd.DatetimeIndex) and not out.index.is_monotonic_increasing:
        out = out.sort_index()

    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if "Open" not in out.columns:
        out["Open"] = out["Close"]
    else:
        out["Open"] = out["Open"].fillna(out["Close"])
    if "High" not in out.columns:
        out["High"] = out[["Open", "Close"]].max(axis=1)
    if "Low" not in out.columns:
        out["Low"] = out[["Open", "Close"]].min(axis=1)
    if "Volume" not in out.columns:
        out["Volume"] = 0.0
    else:
        out["Volume"] = out["Volume"].fillna(0.0)

    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out = out[(out["Open"] > 0) & (out["High"] > 0) & (out["Low"] > 0) & (out["Close"] > 0)]
    if not out.empty and (out["Volume"] > 0).any():
        out = out[out["Volume"] > 0]
    return out


def compute_sma(series: pd.Series, period: int) -> pd.Series:
    """Compute simple moving average over ``period`` bars."""
    if period <= 0:
        raise ValueError("period must be positive")
    s = pd.to_numeric(series, errors="coerce").astype(float)
    return s.rolling(window=period, min_periods=period).mean()


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute causal Wilder Average True Range (ATR)."""
    if period <= 0:
        raise ValueError("period must be positive")
    if df is None or df.empty:
        return pd.Series(dtype=float)

    high = pd.to_numeric(df["High"], errors="coerce").astype(float)
    low = pd.to_numeric(df["Low"], errors="coerce").astype(float)
    close = pd.to_numeric(df["Close"], errors="coerce").astype(float)
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute causal Wilder Relative Strength Index (RSI)."""
    if period <= 0:
        raise ValueError("period must be positive")
    s = pd.to_numeric(close, errors="coerce").astype(float)
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    valid = avg_gain.notna() & avg_loss.notna()
    rsi = pd.Series(np.nan, index=s.index, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
        calc = 100.0 - (100.0 / (1.0 + rs))

    zero_loss = valid & (avg_loss == 0.0)
    both_zero = zero_loss & (avg_gain == 0.0)
    normal = valid & (avg_loss > 0.0)

    rsi = rsi.where(~normal, calc)
    rsi = rsi.where(~(zero_loss & ~both_zero), 100.0)
    rsi = rsi.where(~both_zero, 50.0)
    return rsi


def _extract_price_series(df_or_series: pd.DataFrame | pd.Series, preferred_col: str) -> pd.Series:
    if isinstance(df_or_series, pd.Series):
        return pd.to_numeric(df_or_series, errors="coerce").astype(float)
    col = preferred_col if preferred_col in df_or_series.columns else "Close"
    return pd.to_numeric(df_or_series[col], errors="coerce").astype(float)


def rolling_high(
    df_or_series: pd.DataFrame | pd.Series,
    window: int,
    include_current: bool = False,
) -> pd.Series:
    """Vectorized rolling maximum high; excludes current bar by default for breakout checks."""
    if window <= 0:
        raise ValueError("window must be positive")
    series = _extract_price_series(df_or_series, "High")
    src = series if include_current else series.shift(1)
    return src.rolling(window=window, min_periods=window).max()


def rolling_low(
    df_or_series: pd.DataFrame | pd.Series,
    window: int,
    include_current: bool = False,
) -> pd.Series:
    """Vectorized rolling minimum low; excludes current bar by default."""
    if window <= 0:
        raise ValueError("window must be positive")
    series = _extract_price_series(df_or_series, "Low")
    src = series if include_current else series.shift(1)
    return src.rolling(window=window, min_periods=window).min()


def high_20d(df_or_series: pd.DataFrame | pd.Series, include_current: bool = False) -> pd.Series:
    """Convenience 20-day rolling high helper (prior 20 bars by default)."""
    return rolling_high(df_or_series, window=20, include_current=include_current)


def high_55d(df_or_series: pd.DataFrame | pd.Series, include_current: bool = False) -> pd.Series:
    """Convenience 55-day rolling high helper (prior 55 bars by default)."""
    return rolling_high(df_or_series, window=55, include_current=include_current)


def volume_ratio(
    df: pd.DataFrame,
    window: int = 20,
    include_current: bool = False,
) -> pd.Series:
    """Vectorized current volume divided by ``window``-day average volume."""
    if window <= 0:
        raise ValueError("window must be positive")
    if df is None or df.empty or "Volume" not in df.columns:
        return pd.Series(dtype=float)

    vol = pd.to_numeric(df["Volume"], errors="coerce").astype(float)
    base_src = vol if include_current else vol.shift(1)
    avg_vol = base_src.rolling(window=window, min_periods=window).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = vol / avg_vol.replace(0.0, np.nan)
    return ratio


def swing_highs(df: pd.DataFrame, pivot_bars: int = 3) -> pd.Series:
    """Return strictly causal N-bar pivot highs indexed on their confirmation bar ``p + N``."""
    if pivot_bars <= 0:
        raise ValueError("pivot_bars must be positive")
    if df is None or df.empty or "High" not in df.columns:
        return pd.Series(dtype=float)

    high = pd.to_numeric(df["High"], errors="coerce").astype(float)
    center = high.shift(pivot_bars)
    left_max = high.shift(pivot_bars + 1).rolling(window=pivot_bars, min_periods=pivot_bars).max()
    right_max = high.rolling(window=pivot_bars, min_periods=pivot_bars).max()
    is_pivot = (center >= left_max) & (center > right_max)
    return center.where(is_pivot)


def swing_lows(df: pd.DataFrame, pivot_bars: int = 3) -> pd.Series:
    """Return strictly causal N-bar pivot lows indexed on their confirmation bar ``p + N``."""
    if pivot_bars <= 0:
        raise ValueError("pivot_bars must be positive")
    if df is None or df.empty or "Low" not in df.columns:
        return pd.Series(dtype=float)

    low = pd.to_numeric(df["Low"], errors="coerce").astype(float)
    center = low.shift(pivot_bars)
    left_min = low.shift(pivot_bars + 1).rolling(window=pivot_bars, min_periods=pivot_bars).min()
    right_min = low.rolling(window=pivot_bars, min_periods=pivot_bars).min()
    is_pivot = (center <= left_min) & (center < right_min)
    return center.where(is_pivot)


def nearest_support_resistance(
    df: pd.DataFrame,
    price: float | None = None,
    pivot_bars: int = 3,
    lookback: int = 120,
) -> dict[str, Any]:
    """Identify nearest confirmed swing support below ``price`` and resistance above ``price``."""
    clean = clean_ohlcv(df)
    if clean.empty:
        return {"support": None, "resistance": None}

    window_df = clean.iloc[-lookback:] if lookback > 0 else clean
    ref = float(price) if price is not None else float(window_df["Close"].iloc[-1])

    sh = swing_highs(window_df, pivot_bars=pivot_bars).dropna()
    sl = swing_lows(window_df, pivot_bars=pivot_bars).dropna()

    supports = [float(v) for v in sl.tolist() if float(v) < ref]
    resistances = [float(v) for v in sh.tolist() if float(v) > ref]

    return {
        "support": max(supports) if supports else None,
        "resistance": min(resistances) if resistances else None,
    }
