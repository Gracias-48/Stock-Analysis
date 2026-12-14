"""Walk-forward IDX backtest engine with strict causality, BEI fees, and ARA/ARB handling."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from export_state import sanitize_json
from idx_quant import RiskConfig, idx_tick_size, snap_to_idx_tick
from strategies import (
    Breakout20D,
    BreakoutParams,
    PullbackInUptrend,
    PullbackParams,
    Signal,
    Strategy,
)
from strategies.levels import clean_ohlcv

log = logging.getLogger("backtest.engine")

WIB = timezone(timedelta(hours=7), name="WIB")
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = BASE_DIR / "data"

_DEFAULT_RISK_CFG = RiskConfig()


@dataclass(frozen=True)
class BacktestConfig:
    """Simulation configuration reusing BEI fee rates from ``idx_quant.RiskConfig``."""

    initial_capital_idr: float = 100_000_000.0
    max_risk_pct: float = 1.0
    max_position_pct: float = 25.0
    cash_buffer_pct: float = 10.0
    buy_fee_pct: float = _DEFAULT_RISK_CFG.buy_fee_pct
    sell_fee_pct: float = _DEFAULT_RISK_CFG.sell_fee_pct
    slippage_ticks: int = 1
    enable_ara_arb: bool = True
    in_sample_ratio: float = 0.60
    min_trades_warning: int = 30


@dataclass
class ClosedTrade:
    ticker: str
    strategy: str
    signal_date: str
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    initial_stop: float
    target_price: float
    lots: int
    shares: int
    buy_fee_idr: float
    sell_fee_idr: float
    net_pnl_idr: float
    r_multiple: float
    holding_days: int
    exit_reason: str


@dataclass
class _PendingSignal:
    ticker: str
    signal: Signal
    signal_date: str


@dataclass
class _OpenPosition:
    ticker: str
    strategy: str
    signal_date: str
    entry_date: str
    entry_price: float
    initial_stop: float
    current_stop: float
    target_price: float
    lots: int
    shares: int
    buy_fee_idr: float
    total_cost_idr: float
    max_holding_days: int
    trailing_atr_mult: float | None = None
    highest_close: float = 0.0
    bars_held: int = 0
    last_close: float = 0.0
    pending_forced_exit: bool = False
    entered_today: bool = True


def idx_ara_arb_limits(prev_close: float) -> tuple[float, float]:
    """Official BEI symmetrical auto-rejection limits (regular board) by price tier."""
    pc = float(prev_close)
    if pc <= 50.0:
        pct = 0.35
    elif pc <= 200.0:
        pct = 0.35
    elif pc <= 5000.0:
        pct = 0.25
    else:
        pct = 0.20

    ara = snap_to_idx_tick(pc * (1.0 + pct), "floor")
    arb = max(50.0, snap_to_idx_tick(pc * (1.0 - pct), "ceil"))
    return ara, arb


def apply_buy_slippage(price: float, slippage_ticks: int, cap_high: float | None = None) -> float:
    """Shift fill price unfavorably up by ``slippage_ticks`` BEI ticks, capped at bar High."""
    p = float(price)
    if slippage_ticks > 0:
        p = snap_to_idx_tick(p, "nearest") + float(slippage_ticks * idx_tick_size(p))
        if cap_high is not None and p > float(cap_high):
            p = float(cap_high)
    return float(p)


def apply_sell_slippage(price: float, slippage_ticks: int, floor_low: float | None = None) -> float:
    """Shift fill price unfavorably down by ``slippage_ticks`` BEI ticks, floored at bar Low (>= Rp 50)."""
    p = float(price)
    if slippage_ticks > 0:
        p = max(1.0, snap_to_idx_tick(p, "nearest") - float(slippage_ticks * idx_tick_size(p)))
        if floor_low is not None and p < float(floor_low):
            p = float(floor_low)
    return float(max(1.0, p))


def _normalize_frame_with_date(df: pd.DataFrame) -> pd.DataFrame:
    clean = clean_ohlcv(df)
    if clean.empty:
        return clean

    out = clean.copy()
    if "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    elif isinstance(out.index, pd.DatetimeIndex):
        out["Date"] = out.index.strftime("%Y-%m-%d")
    else:
        out["Date"] = [str(x)[:10] for x in out.index]

    out = out.dropna(subset=["Date"])
    out = out.drop_duplicates(subset=["Date"], keep="last")
    out = out.sort_values("Date").reset_index(drop=True)
    return out


def _empty_metrics(config: BacktestConfig, strategies: list[Strategy]) -> dict[str, Any]:
    return {
        "trade_count": 0,
        "win_rate_pct": 0.0,
        "avg_r": 0.0,
        "expectancy_r": 0.0,
        "profit_factor": 0.0,
        "max_drawdown_pct": 0.0,
        "avg_holding_days": 0.0,
        "total_return_pct": 0.0,
        "net_pnl_idr": 0.0,
        "final_equity_idr": round(config.initial_capital_idr, 2),
        "low_sample_warning": True,
        "by_strategy": {
            s.name: {
                "trade_count": 0,
                "win_rate_pct": 0.0,
                "avg_r": 0.0,
                "expectancy_r": 0.0,
                "profit_factor": 0.0,
                "avg_holding_days": 0.0,
                "net_pnl_idr": 0.0,
                "low_sample_warning": True,
            }
            for s in strategies
        },
        "by_year": {},
        "equity_curve": [],
        "skipped_signals": 0,
    }


def _summarize_trade_group(trades: list[ClosedTrade], min_trades: int) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {
            "trade_count": 0,
            "win_rate_pct": 0.0,
            "avg_r": 0.0,
            "expectancy_r": 0.0,
            "profit_factor": 0.0,
            "avg_holding_days": 0.0,
            "net_pnl_idr": 0.0,
            "low_sample_warning": True,
        }

    wins = [t for t in trades if t.net_pnl_idr > 0]
    gross_profit = sum(t.net_pnl_idr for t in trades if t.net_pnl_idr > 0)
    gross_loss = abs(sum(t.net_pnl_idr for t in trades if t.net_pnl_idr < 0))
    pf: float | None
    if gross_loss > 0:
        pf = round(gross_profit / gross_loss, 3)
    elif gross_profit > 0:
        pf = None
    else:
        pf = 0.0

    avg_r = sum(t.r_multiple for t in trades) / n
    net_pnl = sum(t.net_pnl_idr for t in trades)
    avg_hold = sum(t.holding_days for t in trades) / n

    return {
        "trade_count": n,
        "win_rate_pct": round(len(wins) / n * 100.0, 2),
        "avg_r": round(avg_r, 3),
        "expectancy_r": round(avg_r, 3),
        "profit_factor": pf,
        "avg_holding_days": round(avg_hold, 2),
        "net_pnl_idr": round(net_pnl, 2),
        "low_sample_warning": n < min_trades,
    }


def _compute_max_drawdown_pct(equity_points: list[dict[str, Any]]) -> float:
    if not equity_points:
        return 0.0
    peak = -float("inf")
    max_dd = 0.0
    for pt in equity_points:
        eq = float(pt["equity_idr"])
        if eq > peak:
            peak = eq
        if peak > 0:
            dd = (peak - eq) / peak * 100.0
            if dd > max_dd:
                max_dd = dd
    return round(max_dd, 2)


def run_walk_forward(
    strategies: list[Strategy],
    frames: dict[str, pd.DataFrame],
    config: BacktestConfig | None = None,
    signal_start_date: str | None = None,
    signal_end_date: str | None = None,
    prepared_cache: dict[tuple[str, str], pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Simulate causal bar-by-bar walk-forward execution across ``frames``."""
    cfg = config or BacktestConfig()
    clean_frames: dict[str, pd.DataFrame] = {}
    date_to_idx: dict[str, dict[str, int]] = {}
    all_dates_set: set[str] = set()

    for raw_t, raw_df in (frames or {}).items():
        ticker = str(raw_t).strip().upper().removesuffix(".JK")
        norm = _normalize_frame_with_date(raw_df)
        if norm.empty:
            continue
        clean_frames[ticker] = norm
        dates_list = norm["Date"].tolist()
        date_to_idx[ticker] = {d: i for i, d in enumerate(dates_list)}
        all_dates_set.update(dates_list)

    all_dates = sorted(all_dates_set)
    if not clean_frames or len(all_dates) < 2:
        return {**_empty_metrics(cfg, strategies), "trades": []}

    # Precompute causal indicator tables once per (strategy, ticker)
    prep_map: dict[tuple[str, str], pd.DataFrame] = prepared_cache if prepared_cache is not None else {}
    for strat in strategies:
        for ticker, norm in clean_frames.items():
            key = (strat.name, ticker)
            if key not in prep_map:
                prep_map[key] = strat.prepare_indicators(norm)

    # Fallback ATR series per ticker for trailing stop updates
    from strategies.levels import compute_atr

    atr_by_ticker: dict[str, np.ndarray] = {
        ticker: compute_atr(norm, 14).to_numpy(dtype=float)
        for ticker, norm in clean_frames.items()
    }

    cash_idr = float(cfg.initial_capital_idr)
    open_positions: dict[str, _OpenPosition] = {}
    pending_signals: list[_PendingSignal] = []
    closed_trades: list[ClosedTrade] = []
    equity_curve: list[dict[str, Any]] = []
    skipped_signals = 0

    buy_fee_rate = cfg.buy_fee_pct / 100.0
    sell_fee_rate = cfg.sell_fee_pct / 100.0

    def _close_position(pos: _OpenPosition, exit_date: str, exit_px: float, reason: str) -> None:
        nonlocal cash_idr
        gross_exit = pos.shares * float(exit_px)
        sell_fee_idr = gross_exit * sell_fee_rate
        net_proceeds = gross_exit - sell_fee_idr
        cash_idr += net_proceeds

        net_pnl_idr = net_proceeds - pos.total_cost_idr
        risk_per_share = (
            (pos.entry_price - pos.initial_stop)
            + pos.entry_price * buy_fee_rate
            + pos.initial_stop * sell_fee_rate
        )
        initial_risk_idr = pos.shares * risk_per_share
        r_mult = (net_pnl_idr / initial_risk_idr) if initial_risk_idr > 0 else 0.0

        closed_trades.append(
            ClosedTrade(
                ticker=pos.ticker,
                strategy=pos.strategy,
                signal_date=pos.signal_date,
                entry_date=pos.entry_date,
                exit_date=exit_date,
                entry_price=round(pos.entry_price, 2),
                exit_price=round(float(exit_px), 2),
                initial_stop=round(pos.initial_stop, 2),
                target_price=round(pos.target_price, 2),
                lots=pos.lots,
                shares=pos.shares,
                buy_fee_idr=round(pos.buy_fee_idr, 2),
                sell_fee_idr=round(sell_fee_idr, 2),
                net_pnl_idr=round(net_pnl_idr, 2),
                r_multiple=round(r_mult, 4),
                holding_days=max(1, pos.bars_held),
                exit_reason=reason,
            )
        )

    def _mark_to_market_equity() -> float:
        pos_val = sum(pos.shares * pos.last_close * (1.0 - sell_fee_rate) for pos in open_positions.values())
        return cash_idr + pos_val

    for d_idx, cur_date in enumerate(all_dates):
        # 1. Morning Open exits for existing positions
        for ticker in list(open_positions.keys()):
            pos = open_positions[ticker]
            row_i = date_to_idx[ticker].get(cur_date)
            if row_i is None:
                continue

            row = clean_frames[ticker].iloc[row_i]
            o_px = float(row["Open"])
            h_px = float(row["High"])
            l_px = float(row["Low"])
            prev_c = float(clean_frames[ticker]["Close"].iloc[row_i - 1]) if row_i > 0 else o_px

            _, arb_px = idx_ara_arb_limits(prev_c)
            is_arb_locked = cfg.enable_ara_arb and (o_px == h_px == l_px) and (l_px <= arb_px)

            if pos.pending_forced_exit or o_px <= pos.current_stop:
                if is_arb_locked:
                    pos.pending_forced_exit = True
                    continue
                fill_exit = apply_sell_slippage(o_px, cfg.slippage_ticks, floor_low=l_px)
                reason = "arb_unlock_stop" if pos.pending_forced_exit else "gap_stop"
                pos.bars_held += 1
                _close_position(pos, cur_date, fill_exit, reason)
                del open_positions[ticker]
                continue

            if o_px >= pos.target_price:
                fill_exit = apply_sell_slippage(o_px, cfg.slippage_ticks, floor_low=l_px)
                pos.bars_held += 1
                _close_position(pos, cur_date, fill_exit, "gap_target")
                del open_positions[ticker]
                continue

        # 2. Morning Open entries for signals emitted on D-1 close
        if pending_signals:
            pending_signals.sort(key=lambda ps: (-ps.signal.risk_reward_ratio, ps.ticker))
            cur_equity = _mark_to_market_equity()
            for pend in pending_signals:
                ticker = pend.ticker
                sig = pend.signal
                if ticker in open_positions:
                    skipped_signals += 1
                    continue

                row_i = date_to_idx[ticker].get(cur_date)
                if row_i is None:
                    skipped_signals += 1
                    continue

                row = clean_frames[ticker].iloc[row_i]
                o_px = float(row["Open"])
                h_px = float(row["High"])
                l_px = float(row["Low"])
                prev_c = float(clean_frames[ticker]["Close"].iloc[row_i - 1]) if row_i > 0 else o_px

                if cfg.enable_ara_arb:
                    ara_px, arb_px = idx_ara_arb_limits(prev_c)
                    is_ara_locked = (o_px == h_px == l_px) and (h_px >= ara_px)
                    is_arb_locked = (o_px == h_px == l_px) and (l_px <= arb_px)
                    if is_ara_locked or is_arb_locked:
                        skipped_signals += 1
                        continue

                # Enter ONLY if Open falls inside or below the entry zone
                if o_px > sig.entry_high:
                    skipped_signals += 1
                    continue

                fill_entry = apply_buy_slippage(o_px, cfg.slippage_ticks, cap_high=h_px)
                if fill_entry <= sig.stop_loss:
                    skipped_signals += 1
                    continue

                fee_per_share = fill_entry * buy_fee_rate + sig.stop_loss * sell_fee_rate
                net_risk_per_share = (fill_entry - sig.stop_loss) + fee_per_share
                cost_per_lot = fill_entry * (1.0 + buy_fee_rate) * 100.0
                if net_risk_per_share <= 0 or cost_per_lot <= 0:
                    skipped_signals += 1
                    continue

                max_risk_idr = cur_equity * (cfg.max_risk_pct / 100.0)
                max_pos_idr = cur_equity * (cfg.max_position_pct / 100.0)
                min_cash_reserve = cur_equity * (cfg.cash_buffer_pct / 100.0)
                investable_cash = max(0.0, cash_idr - min_cash_reserve)

                lots_risk = int(max_risk_idr // (net_risk_per_share * 100.0))
                lots_pos = int(max_pos_idr // cost_per_lot)
                lots_cash = int(investable_cash // cost_per_lot)
                lots = max(0, min(lots_risk, lots_pos, lots_cash))

                if lots < 1 or (lots * cost_per_lot) > cash_idr:
                    skipped_signals += 1
                    continue

                buy_gross = lots * 100.0 * fill_entry
                buy_fee_idr = buy_gross * buy_fee_rate
                total_cost = buy_gross + buy_fee_idr
                cash_idr -= total_cost

                open_positions[ticker] = _OpenPosition(
                    ticker=ticker,
                    strategy=sig.strategy,
                    signal_date=pend.signal_date,
                    entry_date=cur_date,
                    entry_price=fill_entry,
                    initial_stop=sig.stop_loss,
                    current_stop=sig.stop_loss,
                    target_price=sig.target_price,
                    lots=lots,
                    shares=lots * 100,
                    buy_fee_idr=buy_fee_idr,
                    total_cost_idr=total_cost,
                    max_holding_days=max(1, sig.max_holding_days),
                    trailing_atr_mult=sig.trailing_atr_mult,
                    highest_close=float(row["Close"]),
                    bars_held=0,
                    last_close=float(row["Close"]),
                    entered_today=True,
                )

            pending_signals.clear()

        # 3. Intraday & Close exits on D
        for ticker in list(open_positions.keys()):
            pos = open_positions[ticker]
            row_i = date_to_idx[ticker].get(cur_date)
            if row_i is None:
                continue

            row = clean_frames[ticker].iloc[row_i]
            o_px = float(row["Open"])
            h_px = float(row["High"])
            l_px = float(row["Low"])
            c_px = float(row["Close"])
            prev_c = float(clean_frames[ticker]["Close"].iloc[row_i - 1]) if row_i > 0 else o_px

            pos.bars_held += 1
            pos.last_close = c_px

            _, arb_px = idx_ara_arb_limits(prev_c)
            is_arb_locked = cfg.enable_ara_arb and (o_px == h_px == l_px) and (l_px <= arb_px)

            # Stop-first if both stop and target touched on same bar
            if l_px <= pos.current_stop:
                if is_arb_locked:
                    pos.pending_forced_exit = True
                else:
                    exit_base = min(o_px, pos.current_stop) if o_px <= pos.current_stop else pos.current_stop
                    fill_exit = apply_sell_slippage(exit_base, cfg.slippage_ticks, floor_low=l_px)
                    reason = "gap_stop" if o_px < pos.current_stop else "stop"
                    _close_position(pos, cur_date, fill_exit, reason)
                    del open_positions[ticker]
                    continue

            if h_px >= pos.target_price:
                fill_exit = apply_sell_slippage(pos.target_price, cfg.slippage_ticks, floor_low=l_px)
                _close_position(pos, cur_date, fill_exit, "target")
                del open_positions[ticker]
                continue

            if pos.bars_held >= pos.max_holding_days:
                if is_arb_locked:
                    pos.pending_forced_exit = True
                else:
                    fill_exit = apply_sell_slippage(c_px, cfg.slippage_ticks, floor_low=l_px)
                    _close_position(pos, cur_date, fill_exit, "time_stop")
                    del open_positions[ticker]
                    continue

            # Optional ATR trailing stop updates at close for D+1 onward
            pos.entered_today = False
            if pos.trailing_atr_mult and pos.trailing_atr_mult > 0:
                atr_val = float(atr_by_ticker[ticker][row_i])
                if not math.isnan(atr_val) and atr_val > 0:
                    pos.highest_close = max(pos.highest_close, c_px)
                    trail_candidate = snap_to_idx_tick(pos.highest_close - pos.trailing_atr_mult * atr_val, "floor")
                    if trail_candidate > pos.current_stop and trail_candidate < c_px:
                        pos.current_stop = trail_candidate

        # 4. Daily Equity Mark-to-Market
        eq_now = _mark_to_market_equity()
        if (signal_start_date is None or cur_date >= signal_start_date) and (
            signal_end_date is None or cur_date <= signal_end_date or open_positions
        ):
            equity_curve.append({"date": cur_date, "equity_idr": round(eq_now, 2)})

        # 5. End-of-day Signal Generation on D close (for D+1 open)
        if d_idx >= len(all_dates) - 1:
            continue
        if signal_start_date and cur_date < signal_start_date:
            continue
        if signal_end_date and cur_date > signal_end_date:
            continue

        for ticker in sorted(clean_frames.keys()):
            if ticker in open_positions:
                continue
            row_i = date_to_idx[ticker].get(cur_date)
            if row_i is None:
                continue

            best_sig: Signal | None = None
            for strat in strategies:
                prep_df = prep_map[(strat.name, ticker)]
                sig = strat.evaluate_at(prep_df, row_i)
                if sig is not None:
                    if best_sig is None or sig.risk_reward_ratio > best_sig.risk_reward_ratio:
                        best_sig = sig
            if best_sig is not None:
                pending_signals.append(_PendingSignal(ticker=ticker, signal=best_sig, signal_date=cur_date))

    # Liquidate any remaining open positions on the final mark-to-market date (clean split isolation)
    final_date = all_dates[-1]
    for ticker in list(open_positions.keys()):
        pos = open_positions[ticker]
        fill_exit = apply_sell_slippage(pos.last_close, cfg.slippage_ticks)
        _close_position(pos, final_date, fill_exit, "end_of_test")
        del open_positions[ticker]
    if equity_curve:
        equity_curve[-1]["equity_idr"] = round(cash_idr, 2)

    overall_stats = _summarize_trade_group(closed_trades, cfg.min_trades_warning)
    by_strategy: dict[str, Any] = {}
    for strat in strategies:
        strat_trades = [t for t in closed_trades if t.strategy == strat.name]
        by_strategy[strat.name] = _summarize_trade_group(strat_trades, cfg.min_trades_warning)

    by_year: dict[str, Any] = {}
    years = sorted({t.exit_date[:4] for t in closed_trades})
    for yr in years:
        yr_trades = [t for t in closed_trades if t.exit_date.startswith(yr)]
        by_year[yr] = _summarize_trade_group(yr_trades, min_trades=0)
        by_year[yr].pop("low_sample_warning", None)

    final_equity = cash_idr
    total_return_pct = ((final_equity / cfg.initial_capital_idr) - 1.0) * 100.0 if cfg.initial_capital_idr > 0 else 0.0

    # Downsample equity curve if huge (> 300 points) for lightweight JSON persistence
    if len(equity_curve) > 300:
        step = max(1, len(equity_curve) // 250)
        sampled_eq = equity_curve[::step]
        if sampled_eq[-1] != equity_curve[-1]:
            sampled_eq.append(equity_curve[-1])
    else:
        sampled_eq = equity_curve

    return {
        **overall_stats,
        "max_drawdown_pct": _compute_max_drawdown_pct(equity_curve),
        "total_return_pct": round(total_return_pct, 2),
        "final_equity_idr": round(final_equity, 2),
        "by_strategy": by_strategy,
        "by_year": by_year,
        "equity_curve": sampled_eq,
        "skipped_signals": skipped_signals,
        "trades": [asdict(t) for t in closed_trades],
    }


def _compute_split_dates(
    frames: dict[str, pd.DataFrame],
    in_sample_ratio: float,
) -> tuple[str | None, str | None, str | None, str | None]:
    """Return (active_start, is_end, oos_start, overall_end) dates after indicator warmup."""
    all_dates_set: set[str] = set()
    max_len = 0
    for df in (frames or {}).values():
        norm = _normalize_frame_with_date(df)
        if not norm.empty:
            all_dates_set.update(norm["Date"].tolist())
            max_len = max(max_len, len(norm))

    all_dates = sorted(all_dates_set)
    if len(all_dates) < 4:
        return None, None, None, None

    warmup = 200 if max_len >= 210 else 0
    active_dates = all_dates[warmup:] if warmup < len(all_dates) - 4 else all_dates
    ratio = max(0.2, min(0.85, float(in_sample_ratio)))
    split_idx = max(1, min(len(active_dates) - 2, int(len(active_dates) * ratio)))

    return (
        active_dates[0],
        active_dates[split_idx - 1],
        active_dates[split_idx],
        active_dates[-1],
    )


def run_backtest(
    strategies: list[Strategy],
    frames: dict[str, pd.DataFrame],
    config: BacktestConfig | None = None,
    universe: str = "IDX80",
    strategy_key: str | None = None,
    period: str = "5y",
    is_tuned: bool = False,
) -> dict[str, Any]:
    """Run In-Sample (earlier 60%), Out-of-Sample (last 40%), and Overall walk-forward backtests."""
    cfg = config or BacktestConfig()
    active_start, is_end, oos_start, overall_end = _compute_split_dates(frames, cfg.in_sample_ratio)

    prepared_cache: dict[tuple[str, str], pd.DataFrame] = {}
    is_res = run_walk_forward(
        strategies,
        frames,
        config=cfg,
        signal_start_date=active_start,
        signal_end_date=is_end,
        prepared_cache=prepared_cache,
    )
    oos_res = run_walk_forward(
        strategies,
        frames,
        config=cfg,
        signal_start_date=oos_start,
        signal_end_date=overall_end,
        prepared_cache=prepared_cache,
    )
    overall_res = run_walk_forward(
        strategies,
        frames,
        config=cfg,
        signal_start_date=active_start,
        signal_end_date=overall_end,
        prepared_cache=prepared_cache,
    )

    s_key = strategy_key or (strategies[0].name if len(strategies) == 1 else "all")
    now_wib = datetime.now(WIB)
    warnings: list[str] = []
    if is_tuned:
        warnings.append("TUNED DATA WARNING: Parameters were selected via in-sample sweep; in-sample metrics are overfit-prone.")
    if is_res["trade_count"] < cfg.min_trades_warning:
        warnings.append(f"In-sample sample size below {cfg.min_trades_warning} trades ({is_res['trade_count']}).")
    if oos_res["trade_count"] < cfg.min_trades_warning:
        warnings.append(f"Out-of-sample sample size below {cfg.min_trades_warning} trades ({oos_res['trade_count']}).")

    report = {
        "schema_version": "1.0",
        "kind": "backtest",
        "generated_at": now_wib.isoformat(),
        "as_of": overall_end or now_wib.strftime("%Y-%m-%d"),
        "strategy": s_key,
        "strategies": [s.name for s in strategies],
        "universe": universe.upper(),
        "period": period,
        "is_tuned": bool(is_tuned),
        "warnings": warnings,
        "config": asdict(cfg),
        "split": {
            "in_sample_ratio": cfg.in_sample_ratio,
            "active_start": active_start,
            "in_sample_end": is_end,
            "out_of_sample_start": oos_start,
            "end": overall_end,
        },
        "in_sample": is_res,
        "out_of_sample": oos_res,
        "overall": overall_res,
    }
    return sanitize_json(report)


def _sweep_candidates(strategy: Strategy) -> list[Strategy]:
    """Generate conservative parameter variations on In-Sample data only."""
    if isinstance(strategy, PullbackInUptrend):
        p = strategy.params
        candidates = []
        for tol in (0.6, 0.75, 1.0):
            for rsi_hi in (52.0, 55.0, 60.0):
                for hold in (10, 15):
                    candidates.append(
                        PullbackInUptrend(
                            replace(p, pullback_atr_tolerance=tol, rsi_max=rsi_hi, max_holding_days=hold)
                        )
                    )
        return candidates
    if isinstance(strategy, Breakout20D):
        p = strategy.params
        candidates = []
        for min_vol in (1.3, 1.5, 1.8):
            for ext in (0.8, 1.0, 1.5):
                for trail in (False, True):
                    candidates.append(
                        Breakout20D(
                            replace(p, min_vol_ratio=min_vol, max_extension_atr=ext, use_trailing_stop=trail)
                        )
                    )
        return candidates
    return [strategy]


def run_parameter_sweep(
    strategy: Strategy,
    frames: dict[str, pd.DataFrame],
    config: BacktestConfig | None = None,
    universe: str = "IDX80",
    period: str = "5y",
) -> dict[str, Any]:
    """Tune on In-Sample (first 60%) ONLY, then evaluate the selected params once on Out-of-Sample."""
    cfg = config or BacktestConfig()
    active_start, is_end, _, _ = _compute_split_dates(frames, cfg.in_sample_ratio)
    candidates = _sweep_candidates(strategy)

    leaderboard: list[dict[str, Any]] = []
    best_strat = strategy
    best_score = -float("inf")

    for cand in candidates:
        res_is = run_walk_forward(
            [cand],
            frames,
            config=cfg,
            signal_start_date=active_start,
            signal_end_date=is_end,
        )
        # Rank In-Sample candidates by expectancy_r while penalizing tiny samples (<10 trades)
        cnt = res_is["trade_count"]
        score = res_is["expectancy_r"] if cnt >= 10 else (res_is["expectancy_r"] - 1.0)
        leaderboard.append(
            {
                "params": asdict(cand.params),
                "is_tuned_metric": True,
                "in_sample_trades": cnt,
                "in_sample_win_rate_pct": res_is["win_rate_pct"],
                "in_sample_expectancy_r": res_is["expectancy_r"],
                "in_sample_profit_factor": res_is["profit_factor"],
            }
        )
        if score > best_score:
            best_score = score
            best_strat = cand

    leaderboard.sort(
        key=lambda row: (row["in_sample_trades"] >= 10, row["in_sample_expectancy_r"]),
        reverse=True,
    )

    report = run_backtest(
        [best_strat],
        frames,
        config=cfg,
        universe=universe,
        strategy_key=best_strat.name,
        period=period,
        is_tuned=True,
    )
    report["tuned_params"] = asdict(best_strat.params)
    report["sweep_leaderboard"] = leaderboard[:10]
    return sanitize_json(report)


def _fmt_pf(val: Any) -> str:
    if val is None:
        return "inf"
    return f"{float(val):.2f}"


def format_backtest_markdown(report: dict[str, Any]) -> str:
    """Format clean English Markdown summary highlighting IS vs OOS and warnings."""
    strat = report.get("strategy", "all")
    uni = report.get("universe", "IDX80")
    split = report.get("split", {})
    lines = [
        f"# Backtest Report: `{strat}` on `{uni}`",
        "",
        f"- **Generated:** {report.get('generated_at', '-')}",
        f"- **Period:** `{report.get('period', '5y')}` | **Split:** In-Sample `{split.get('active_start')}` -> `{split.get('in_sample_end')}` ({int(float(split.get('in_sample_ratio', 0.6)) * 100)}%) | Out-of-Sample `{split.get('out_of_sample_start')}` -> `{split.get('end')}`",
    ]
    if report.get("is_tuned"):
        lines.append("- **⚠️ PARAMETER SWEEP (TUNED DATA):** In-sample numbers were selected over a grid search (`is_tuned=True`). Rely ONLY on the Out-of-Sample row to judge edge.")
    for w in report.get("warnings") or []:
        lines.append(f"- **Warning:** {w}")

    lines.extend([
        "",
        "## In-Sample vs Out-of-Sample Summary",
        "| Window | Trades | Win Rate | Avg R | Expectancy | Profit Factor | Max DD | Avg Hold (d) | Net Return | Tuned? |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for label, key, tuned_flag in (
        ("In-Sample (60%)", "in_sample", "YES (tuned)" if report.get("is_tuned") else "No"),
        ("Out-of-Sample (40%)", "out_of_sample", "No (OOS)"),
        ("Overall", "overall", "Mixed" if report.get("is_tuned") else "No"),
    ):
        m = report.get(key) or {}
        lines.append(
            f"| {label} | {m.get('trade_count', 0)} | {m.get('win_rate_pct', 0.0):.1f}% | "
            f"{m.get('avg_r', 0.0):+.3f}R | {m.get('expectancy_r', 0.0):+.3f}R | {_fmt_pf(m.get('profit_factor'))} | "
            f"{m.get('max_drawdown_pct', 0.0):.2f}% | {m.get('avg_holding_days', 0.0):.1f} | "
            f"{m.get('total_return_pct', 0.0):+.2f}% | {tuned_flag} |"
        )

    oos = report.get("out_of_sample") or {}
    if len(report.get("strategies") or []) > 1 and isinstance(oos.get("by_strategy"), dict):
        lines.extend([
            "",
            "## Out-of-Sample Breakdown by Strategy",
            "| Strategy | Trades | Win Rate | Avg R | Expectancy | Profit Factor | Avg Hold (d) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for s_name, sm in oos["by_strategy"].items():
            lines.append(
                f"| `{s_name}` | {sm.get('trade_count', 0)} | {sm.get('win_rate_pct', 0.0):.1f}% | "
                f"{sm.get('avg_r', 0.0):+.3f}R | {sm.get('expectancy_r', 0.0):+.3f}R | "
                f"{_fmt_pf(sm.get('profit_factor'))} | {sm.get('avg_holding_days', 0.0):.1f} |"
            )

    by_year = (report.get("overall") or {}).get("by_year") or {}
    if by_year:
        lines.extend([
            "",
            "## Overall Breakdown by Year",
            "| Year | Trades | Win Rate | Avg R | Profit Factor | Net PnL (IDR) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for yr, ym in sorted(by_year.items()):
            lines.append(
                f"| {yr} | {ym.get('trade_count', 0)} | {ym.get('win_rate_pct', 0.0):.1f}% | "
                f"{ym.get('avg_r', 0.0):+.3f}R | {_fmt_pf(ym.get('profit_factor'))} | {ym.get('net_pnl_idr', 0.0):,.0f} |"
            )

    return "\n".join(lines)


def save_backtest_json(
    report: dict[str, Any],
    data_dir: Path | None = None,
    run_date: str | None = None,
) -> Path:
    """Persist backtest report to ``data/backtests/<strategy>_<date>.json``."""
    out_dir = (data_dir or DEFAULT_DATA_DIR) / "backtests"
    out_dir.mkdir(parents=True, exist_ok=True)
    strat = str(report.get("strategy") or "backtest").strip().lower()
    dt_str = run_date or datetime.now(WIB).strftime("%Y-%m-%d")
    out_path = out_dir / f"{strat}_{dt_str}.json"
    out_path.write_text(json.dumps(sanitize_json(report), indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def load_latest_backtest_stats(
    strategy_name: str,
    data_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Load the most recent backtest stats block for ``strategy_name`` (OOS preferred over overall)."""
    bt_dir = (data_dir or DEFAULT_DATA_DIR) / "backtests"
    if not bt_dir.exists() or not bt_dir.is_dir():
        return None

    candidates = sorted(
        list(bt_dir.glob(f"{strategy_name}_*.json")) + list(bt_dir.glob("all_*.json")),
        key=lambda p: (p.name.startswith(f"{strategy_name}_"), p.stat().st_mtime, p.name),
        reverse=True,
    )
    for path in candidates:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if doc.get("is_tuned"):
            continue
        oos = doc.get("out_of_sample") or {}
        overall = doc.get("overall") or {}

        def _extract_block(split_doc: dict[str, Any]) -> dict[str, Any]:
            by_s = split_doc.get("by_strategy") or {}
            if strategy_name in by_s:
                return dict(by_s[strategy_name])
            if doc.get("strategy") == strategy_name:
                return {
                    "trade_count": split_doc.get("trade_count", 0),
                    "win_rate_pct": split_doc.get("win_rate_pct", 0.0),
                    "avg_r": split_doc.get("avg_r", 0.0),
                    "expectancy_r": split_doc.get("expectancy_r", 0.0),
                    "profit_factor": split_doc.get("profit_factor", 0.0),
                    "avg_holding_days": split_doc.get("avg_holding_days", 0.0),
                    "low_sample_warning": split_doc.get("low_sample_warning", True),
                }
            return {}

        oos_block = _extract_block(oos)
        overall_block = _extract_block(overall)
        chosen = oos_block if (oos_block.get("trade_count", 0) or 0) > 0 else overall_block
        if not chosen:
            continue
        split_label = "out_of_sample" if chosen is oos_block else "overall"
        return {
            "strategy": strategy_name,
            "universe": doc.get("universe", "IDX80"),
            "as_of": doc.get("as_of", ""),
            "split_label": split_label,
            "trade_count": int(chosen.get("trade_count") or 0),
            "win_rate_pct": float(chosen.get("win_rate_pct") or 0.0),
            "avg_r": float(chosen.get("avg_r") or 0.0),
            "expectancy_r": float(chosen.get("expectancy_r") or 0.0),
            "profit_factor": chosen.get("profit_factor"),
            "low_sample_warning": bool(chosen.get("low_sample_warning", True)),
            "in_sample": _extract_block(doc.get("in_sample") or {}),
            "out_of_sample": oos_block,
            "overall": overall_block,
            "source_file": path.name,
        }
    return None
