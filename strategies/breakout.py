"""Breakout-20D deterministic strategy with volume and extension filters."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from idx_quant import idx_tick_size
from strategies.base import Signal, Strategy, build_normalized_signal
from strategies.levels import (
    clean_ohlcv,
    compute_atr,
    compute_sma,
    high_20d,
    rolling_high,
    rolling_low,
    volume_ratio,
)


@dataclass(frozen=True)
class BreakoutParams:
    """Configurable thresholds for ``Breakout20D`` (no magic numbers)."""

    breakout_window: int = 20
    base_low_window: int = 10
    sma_trend_period: int = 200
    vol_window: int = 20
    min_vol_ratio: float = 1.5
    atr_period: int = 14
    max_extension_atr: float = 1.0
    entry_buffer_atr: float = 0.20
    stop_atr_mult: float = 1.5
    base_low_buffer_atr: float = 0.20
    primary_target_r: float = 2.0
    secondary_target_r: float = 3.0
    min_rr: float = 1.5
    use_trailing_stop: bool = False
    trailing_atr_mult: float = 2.5
    max_holding_days: int = 15


class Breakout20D(Strategy):
    """Detects volume-confirmed 20D high breakouts above SMA200 without chasing extended moves."""

    name = "breakout_20d"
    display_name = "Breakout 20D"

    def __init__(self, params: BreakoutParams | None = None) -> None:
        self.params = params or BreakoutParams()

    def prepare_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        out = clean_ohlcv(df)
        if out.empty:
            return out

        out["PRIOR_HIGH_20"] = (
            high_20d(out, include_current=False)
            if p.breakout_window == 20
            else rolling_high(out, window=p.breakout_window, include_current=False)
        )
        out["BASE_LOW"] = rolling_low(out["Low"], window=p.base_low_window, include_current=True)
        out["SMA_TREND"] = compute_sma(out["Close"], p.sma_trend_period)
        out["ATR"] = compute_atr(out, period=p.atr_period)
        out["VOL_RATIO"] = volume_ratio(out, window=p.vol_window, include_current=False)
        return out

    def evaluate_at(self, prepared_df: pd.DataFrame, idx: int) -> Signal | None:
        p = self.params
        if prepared_df is None or prepared_df.empty or idx < 0 or idx >= len(prepared_df):
            return None

        row = prepared_df.iloc[idx]
        close = float(row["Close"])
        prior_high = row["PRIOR_HIGH_20"]
        base_low = row["BASE_LOW"]
        sma_trend = row["SMA_TREND"]
        atr = row["ATR"]
        vr = row["VOL_RATIO"]

        if any(pd.isna(v) for v in (close, prior_high, base_low, sma_trend, atr, vr)):
            return None

        prior_high_f = float(prior_high)
        base_low_f = float(base_low)
        sma_trend_f = float(sma_trend)
        atr_f = float(atr)
        vr_f = float(vr)

        if atr_f <= 0 or prior_high_f <= 0:
            return None

        # 1. Breakout above prior N-day high, above SMA200, with volume surge
        if close <= prior_high_f:
            return None
        if close <= sma_trend_f:
            return None
        if vr_f < p.min_vol_ratio:
            return None

        # 2. Reject over-extended breakouts
        extension_atr = (close - prior_high_f) / atr_f
        if extension_atr > p.max_extension_atr:
            return None

        # 3. Entry zone: breakout level up to buffer
        raw_entry_low = prior_high_f
        raw_entry_high = max(raw_entry_low, close + p.entry_buffer_atr * atr_f)

        # 4. Stop: max(entry - 1.5*ATR, base_low - buffer); fallback to atr_stop if base_stop >= entry_low
        est_mid = 0.5 * (raw_entry_low + raw_entry_high)
        tick_floor = float(idx_tick_size(est_mid))
        atr_stop = est_mid - p.stop_atr_mult * atr_f
        base_stop = base_low_f - p.base_low_buffer_atr * atr_f
        raw_stop = max(atr_stop, base_stop)
        if raw_stop >= raw_entry_low:
            raw_stop = atr_stop
        if raw_stop <= 0:
            return None

        # 5. Targets: 2R and 3R (+ optional ATR trailing stop)
        est_risk = max(est_mid - raw_stop, tick_floor)
        raw_target_2r = est_mid + p.primary_target_r * est_risk
        raw_target_3r = est_mid + p.secondary_target_r * est_risk

        primary_raw_target = raw_target_3r if p.use_trailing_stop else raw_target_2r
        trailing_mult = p.trailing_atr_mult if p.use_trailing_stop else None

        pct_above = (close - prior_high_f) / prior_high_f * 100.0
        rationale = [
            f"Close +{pct_above:.1f}% di atas High {p.breakout_window}H (Rp {prior_high_f:,.0f}) dengan volume {vr_f:.2f}x rata-rata {p.vol_window}H",
            f"Tren primer positif di atas SMA{p.sma_trend_period} (Rp {sma_trend_f:,.0f}); ekstensi terkendali {extension_atr:.2f}x ATR",
        ]

        sig = build_normalized_signal(
            strategy=self.name,
            display_name=self.display_name,
            entry_low=raw_entry_low,
            entry_high=raw_entry_high,
            stop_loss=raw_stop,
            target_price=primary_raw_target,
            current_price=close,
            atr=atr_f,
            rationale=rationale,
            invalidation="",
            max_holding_days=p.max_holding_days,
            secondary_target_price=raw_target_3r,
            trailing_atr_mult=trailing_mult,
            meta={
                "prior_high": round(prior_high_f, 2),
                "base_low": round(base_low_f, 2),
                "vol_ratio": round(vr_f, 3),
                "extension_atr": round(extension_atr, 3),
                "atr": round(atr_f, 2),
                "use_trailing_stop": p.use_trailing_stop,
            },
        )
        if sig.stop_loss >= sig.entry_low or sig.risk_reward_ratio < p.min_rr:
            return None

        if sig.secondary_target_price and sig.secondary_target_price > sig.target_price:
            sig.rationale.append(
                f"Target bertahap {p.primary_target_r:.0f}R Rp {sig.target_price:,.0f} (ekstensi {p.secondary_target_r:.0f}R Rp {sig.secondary_target_price:,.0f})"
            )
        sig.invalidation = (
            f"Breakout gagal bertahan di atas basis Rp {prior_high_f:,.0f} "
            f"dan menembus Stop Loss Rp {sig.stop_loss:,.0f}."
        )
        return sig

    def nearest_trigger_hint(self, df: pd.DataFrame) -> str | None:
        p = self.params
        prepared = self.prepare_indicators(df)
        if prepared.empty:
            return None
        row = prepared.iloc[-1]
        close = row["Close"]
        sma_trend = row["SMA_TREND"]
        if pd.isna(close) or pd.isna(sma_trend):
            return None
        recent_hi = rolling_high(prepared, window=p.breakout_window, include_current=True).iloc[-1]
        if pd.isna(recent_hi):
            return None
        return (
            f"Breakout {p.breakout_window}D: aktif jika tutup di atas Rp {float(recent_hi):,.0f} "
            f"(dengan Close > SMA{p.sma_trend_period} Rp {float(sma_trend):,.0f} & volume >= {p.min_vol_ratio:.1f}x rata-rata {p.vol_window}H)"
        )
