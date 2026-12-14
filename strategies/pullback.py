"""Pullback-in-Uptrend deterministic strategy for IDX swing trading."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from idx_quant import idx_tick_size
from strategies.base import Signal, Strategy, build_normalized_signal
from strategies.levels import (
    clean_ohlcv,
    compute_atr,
    compute_rsi,
    compute_sma,
    swing_highs,
    swing_lows,
)


@dataclass(frozen=True)
class PullbackParams:
    """Configurable thresholds for ``PullbackInUptrend`` (no magic numbers)."""

    sma_fast: int = 20
    sma_mid: int = 50
    sma_slow: int = 200
    sma_slope_bars: int = 5
    atr_period: int = 14
    rsi_period: int = 14
    rsi_min: float = 40.0
    rsi_max: float = 55.0
    vol_window: int = 20
    pullback_vol_bars: int = 3
    max_pullback_vol_ratio: float = 0.95
    max_last_vol_ratio: float = 1.10
    pullback_atr_tolerance: float = 0.75
    entry_low_atr_buffer: float = 0.25
    entry_high_atr_buffer: float = 0.15
    stop_atr_buffer: float = 0.50
    target_r_multiple: float = 2.0
    min_rr: float = 1.5
    pivot_bars: int = 3
    swing_lookback: int = 60
    max_holding_days: int = 10


class PullbackInUptrend(Strategy):
    """Detects orderly pullbacks to SMA20/SMA50 inside a confirmed SMA200 uptrend."""

    name = "pullback_uptrend"
    display_name = "Pullback in Uptrend"

    def __init__(self, params: PullbackParams | None = None) -> None:
        self.params = params or PullbackParams()

    def prepare_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        out = clean_ohlcv(df)
        if out.empty:
            return out

        out["SMA_FAST"] = compute_sma(out["Close"], p.sma_fast)
        out["SMA_MID"] = compute_sma(out["Close"], p.sma_mid)
        out["SMA_SLOW"] = compute_sma(out["Close"], p.sma_slow)
        out["SMA_MID_PREV"] = out["SMA_MID"].shift(p.sma_slope_bars)
        out["ATR"] = compute_atr(out, period=p.atr_period)
        out["RSI"] = compute_rsi(out["Close"], period=p.rsi_period)

        vol = pd.to_numeric(out["Volume"], errors="coerce").astype(float)
        out["VOL_BASE"] = vol.shift(1).rolling(window=p.vol_window, min_periods=p.vol_window).mean()
        out["VOL_PULLBACK"] = vol.rolling(window=p.pullback_vol_bars, min_periods=p.pullback_vol_bars).mean()

        out["SW_HIGH"] = swing_highs(out, pivot_bars=p.pivot_bars)
        out["SW_LOW"] = swing_lows(out, pivot_bars=p.pivot_bars)
        return out

    def evaluate_at(self, prepared_df: pd.DataFrame, idx: int) -> Signal | None:
        p = self.params
        if prepared_df is None or prepared_df.empty or idx < 0 or idx >= len(prepared_df):
            return None

        row = prepared_df.iloc[idx]
        close = float(row["Close"])
        sma_fast = row["SMA_FAST"]
        sma_mid = row["SMA_MID"]
        sma_slow = row["SMA_SLOW"]
        sma_mid_prev = row["SMA_MID_PREV"]
        atr = row["ATR"]
        rsi = row["RSI"]
        vol_curr = row["Volume"]
        vol_base = row["VOL_BASE"]
        vol_pb = row["VOL_PULLBACK"]

        required = (close, sma_fast, sma_mid, sma_slow, sma_mid_prev, atr, rsi, vol_curr, vol_base, vol_pb)
        if any(pd.isna(v) for v in required):
            return None

        sma_fast_f = float(sma_fast)
        sma_mid_f = float(sma_mid)
        sma_slow_f = float(sma_slow)
        sma_mid_prev_f = float(sma_mid_prev)
        atr_f = float(atr)
        rsi_f = float(rsi)
        vol_curr_f = float(vol_curr)
        vol_base_f = float(vol_base)
        vol_pb_f = float(vol_pb)

        if atr_f <= 0 or vol_base_f <= 0:
            return None

        # 1. Uptrend alignment & positive SMA50 slope
        if not (close > sma_mid_f > sma_slow_f and sma_mid_f > sma_mid_prev_f):
            return None

        # 2. Price pulled back to SMA20/SMA50 zone within ATR tolerance
        zone_low = min(sma_fast_f, sma_mid_f) - p.pullback_atr_tolerance * atr_f
        zone_high = max(sma_fast_f, sma_mid_f) + p.pullback_atr_tolerance * atr_f
        if not (zone_low <= close <= zone_high):
            return None

        # 3. Cooled RSI within configured band
        if not (p.rsi_min <= rsi_f <= p.rsi_max):
            return None

        # 4. Contracting pullback volume
        pb_vol_ratio = vol_pb_f / vol_base_f
        last_vol_ratio = vol_curr_f / vol_base_f
        if pb_vol_ratio > p.max_pullback_vol_ratio or last_vol_ratio > p.max_last_vol_ratio:
            return None

        # 5. Recent confirmed swing low strictly up to idx (causal)
        start_idx = max(0, idx - p.swing_lookback + 1)
        sw_lows = prepared_df["SW_LOW"].iloc[start_idx : idx + 1].dropna()
        valid_lows = [float(v) for v in sw_lows.tolist() if float(v) < close]
        if not valid_lows:
            return None
        recent_sw_low = valid_lows[-1]

        raw_stop = recent_sw_low - p.stop_atr_buffer * atr_f
        if raw_stop <= 0:
            return None

        # 6. Entry zone around pullback support
        support_anchor = max(sma_mid_f, min(close, sma_fast_f))
        tick_floor = float(idx_tick_size(close))
        raw_entry_low = max(
            raw_stop + tick_floor,
            min(close, support_anchor) - p.entry_low_atr_buffer * atr_f,
        )
        raw_entry_high = max(raw_entry_low, close + p.entry_high_atr_buffer * atr_f)

        # 7. Target: prior swing high or 2R, whichever comes first
        est_mid = 0.5 * (raw_entry_low + raw_entry_high)
        est_risk = max(est_mid - raw_stop, tick_floor)
        two_r_target = est_mid + p.target_r_multiple * est_risk

        sw_highs = prepared_df["SW_HIGH"].iloc[start_idx : idx + 1].dropna()
        valid_highs = [float(v) for v in sw_highs.tolist() if float(v) > raw_entry_high]
        if valid_highs:
            prior_sw_high = valid_highs[-1]
        else:
            prior_high_slice = prepared_df["High"].iloc[start_idx : idx + 1]
            max_hist_high = float(prior_high_slice.max()) if not prior_high_slice.empty else 0.0
            prior_sw_high = max_hist_high if max_hist_high > raw_entry_high else float(np.inf)

        raw_target = min(prior_sw_high, two_r_target) if np.isfinite(prior_sw_high) else two_r_target
        if raw_target <= raw_entry_high:
            return None

        dist_sma20_pct = (close - sma_fast_f) / sma_fast_f * 100.0 if sma_fast_f > 0 else 0.0
        target_label = "prior swing high" if raw_target < two_r_target else f"{p.target_r_multiple:.1f}R"

        rationale = [
            f"Tren naik valid: Close Rp {close:,.0f} > SMA{p.sma_mid} Rp {sma_mid_f:,.0f} > SMA{p.sma_slow} Rp {sma_slow_f:,.0f} (slope SMA{p.sma_mid} positif)",
            f"Pullback terkendali di area SMA{p.sma_fast}/SMA{p.sma_mid} ({dist_sma20_pct:+.1f}% vs SMA{p.sma_fast}, RSI {rsi_f:.1f})",
            f"Volume menyusut saat pullback ({pb_vol_ratio:.2f}x rata-rata {p.vol_window}H; hari terakhir {last_vol_ratio:.2f}x)",
        ]

        sig = build_normalized_signal(
            strategy=self.name,
            display_name=self.display_name,
            entry_low=raw_entry_low,
            entry_high=raw_entry_high,
            stop_loss=raw_stop,
            target_price=raw_target,
            current_price=close,
            atr=atr_f,
            rationale=rationale,
            invalidation="",
            max_holding_days=p.max_holding_days,
            meta={
                "recent_swing_low": round(recent_sw_low, 2),
                "prior_swing_high": round(prior_sw_high, 2) if np.isfinite(prior_sw_high) else None,
                "target_basis": target_label,
                "rsi": round(rsi_f, 2),
                "pb_vol_ratio": round(pb_vol_ratio, 3),
                "last_vol_ratio": round(last_vol_ratio, 3),
                "atr": round(atr_f, 2),
            },
        )
        if sig.stop_loss >= sig.entry_low or sig.risk_reward_ratio < p.min_rr:
            return None

        sig.invalidation = (
            f"Penutupan harian menembus bawah swing low / Stop Loss Rp {sig.stop_loss:,.0f} "
            f"atau struktur melemah di bawah SMA{p.sma_mid} (Rp {sma_mid_f:,.0f})."
        )
        return sig

    def nearest_trigger_hint(self, df: pd.DataFrame) -> str | None:
        p = self.params
        prepared = self.prepare_indicators(df)
        if prepared.empty:
            return None
        row = prepared.iloc[-1]
        close = row["Close"]
        sma_fast = row["SMA_FAST"]
        sma_mid = row["SMA_MID"]
        sma_slow = row["SMA_SLOW"]
        atr = row["ATR"]
        if any(pd.isna(v) for v in (close, sma_fast, sma_mid, sma_slow, atr)):
            return None
        if float(close) > float(sma_mid) > float(sma_slow):
            z_lo = min(float(sma_fast), float(sma_mid))
            z_hi = max(float(sma_fast), float(sma_mid))
            return (
                f"Pullback Uptrend: pantau koreksi ke zona SMA{p.sma_mid}–SMA{p.sma_fast} "
                f"(Rp {z_lo:,.0f} – Rp {z_hi:,.0f}) dengan RSI {p.rsi_min:.0f}-{p.rsi_max:.0f} & volume menyusut"
            )
        return None
