"""Failure-mode diagnostics and seeded random-entry baselines for IDX backtests."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import pandas as pd

from backtest.engine import (
    DEFAULT_DATA_DIR,
    IDX_TICK_BANDS,
    BacktestConfig,
    _compute_split_dates,
    _normalize_frame_with_date,
    prepare_walk_forward_env,
    run_backtest,
    run_walk_forward,
    save_backtest_json,
    save_backtest_summary,
)
from export_state import sanitize_json
from idx_quant import idx_tick_size
from strategies import Breakout20D, PullbackInUptrend, Signal, Strategy, build_normalized_signal
from strategies.levels import clean_ohlcv, compute_atr

log = logging.getLogger("backtest.diagnostics")

WIB = timezone(timedelta(hours=7), name="WIB")

EXIT_REASON_ORDER: tuple[str, ...] = (
    "stop",
    "target",
    "time_stop",
    "gap_stop",
    "gap_target",
    "arb_unlock_stop",
    "end_of_test",
)
CORE_EXIT_REASONS: frozenset[str] = frozenset({"stop", "target", "time_stop", "gap_stop"})


def _safe_mean(vals: list[float]) -> float:
    return (sum(vals) / len(vals)) if vals else 0.0


def _safe_median(vals: list[float]) -> float:
    return float(median(vals)) if vals else 0.0


def _pct_share(part: int, total: int) -> float:
    return round((part / total * 100.0), 2) if total > 0 else 0.0


def _summarize_bucket(rows: list[dict[str, Any]], total_trades: int) -> dict[str, Any]:
    cnt = len(rows)
    if cnt == 0:
        return {
            "count": 0,
            "share_pct": 0.0,
            "win_rate_pct": 0.0,
            "avg_gross_r": 0.0,
            "avg_cost_r": 0.0,
            "avg_r": 0.0,
            "avg_stop_distance_pct": 0.0,
            "avg_cost_pct_of_stop": 0.0,
        }
    wins = sum(1 for r in rows if float(r.get("net_pnl_idr") or 0.0) > 0.0)
    return {
        "count": cnt,
        "share_pct": _pct_share(cnt, total_trades),
        "win_rate_pct": round(wins / cnt * 100.0, 2),
        "avg_gross_r": round(_safe_mean([float(r.get("gross_r") or 0.0) for r in rows]), 4),
        "avg_cost_r": round(_safe_mean([float(r.get("cost_r") or 0.0) for r in rows]), 4),
        "avg_r": round(_safe_mean([float(r.get("r_multiple") or 0.0) for r in rows]), 4),
        "avg_stop_distance_pct": round(_safe_mean([float(r.get("stop_distance_pct") or 0.0) for r in rows]), 3),
        "avg_cost_pct_of_stop": round(_safe_mean([float(r.get("cost_pct_of_stop") or 0.0) for r in rows]), 3),
    }


def _extract_universe_turnovers(
    frames: dict[str, pd.DataFrame],
    start_date: str | None,
    end_date: str | None,
    already_normalized: bool = False,
) -> list[float]:
    vals: list[float] = []
    for raw_df in (frames or {}).values():
        norm = raw_df if already_normalized else _normalize_frame_with_date(raw_df)
        if norm.empty:
            continue
        t20 = (norm["Close"] * norm["Volume"]).rolling(window=20, min_periods=5).mean()
        mask = pd.Series(True, index=norm.index)
        if start_date:
            mask &= norm["Date"] >= start_date
        if end_date:
            mask &= norm["Date"] <= end_date
        sub = t20[mask].dropna()
        vals.extend(float(v) for v in sub.tolist() if float(v) > 0.0)
    return vals


def compute_trade_diagnostics(
    trades: list[dict[str, Any]],
    universe_turnover_values: list[float] | None = None,
) -> dict[str, Any]:
    """Compute granular friction, exit-reason, stop-distance, tick-band, turnover-quartile, and MFE/MAE diagnostics."""
    n = len(trades)
    if n == 0:
        return {
            "trade_count": 0,
            "win_rate_pct": 0.0,
            "avg_gross_r": 0.0,
            "total_gross_r": 0.0,
            "avg_cost_r": 0.0,
            "total_cost_r": 0.0,
            "avg_fee_r": 0.0,
            "avg_slippage_r": 0.0,
            "avg_net_r": 0.0,
            "total_net_r": 0.0,
            "total_gross_pnl_idr": 0.0,
            "total_cost_idr": 0.0,
            "total_net_pnl_idr": 0.0,
            "friction_share_of_loss_pct": 0.0,
            "exit_reasons": {
                r: {"count": 0, "share_pct": 0.0, "avg_r": 0.0, "avg_gross_r": 0.0}
                for r in ("stop", "target", "time_stop", "gap_stop")
            },
            "stop_distance": {
                "avg_stop_distance_pct": 0.0,
                "median_stop_distance_pct": 0.0,
                "avg_cost_pct_of_stop": 0.0,
                "median_cost_pct_of_stop": 0.0,
            },
            "by_tick_band": {label: _summarize_bucket([], 0) for label, _, _ in IDX_TICK_BANDS},
            "turnover_quartiles": {"cutoffs_idr_b": [], "buckets": {}},
            "excursion": {
                "avg_mfe_r": 0.0,
                "median_mfe_r": 0.0,
                "avg_mae_r": 0.0,
                "median_mae_r": 0.0,
                "winners_avg_mfe_r": 0.0,
                "losers_avg_mfe_r": 0.0,
                "losers_avg_mae_r": 0.0,
            },
        }

    gross_rs = [float(t.get("gross_r") or 0.0) for t in trades]
    cost_rs = [float(t.get("cost_r") or 0.0) for t in trades]
    fee_rs = [float(t.get("fee_r") or 0.0) for t in trades]
    slip_rs = [float(t.get("slippage_r") or 0.0) for t in trades]
    net_rs = [float(t.get("r_multiple") or 0.0) for t in trades]

    gross_pnls = [float(t.get("gross_pnl_idr") or 0.0) for t in trades]
    cost_pnls = [float(t.get("total_cost_friction_idr") or 0.0) for t in trades]
    net_pnls = [float(t.get("net_pnl_idr") or 0.0) for t in trades]

    wins = [t for t in trades if float(t.get("net_pnl_idr") or 0.0) > 0.0]
    losers = [t for t in trades if float(t.get("net_pnl_idr") or 0.0) <= 0.0]

    avg_gross_r = _safe_mean(gross_rs)
    avg_cost_r = _safe_mean(cost_rs)
    avg_net_r = _safe_mean(net_rs)
    if avg_net_r < 0:
        friction_share = 100.0 if avg_gross_r >= 0 else min(100.0, round(avg_cost_r / abs(avg_net_r) * 100.0, 1))
    else:
        friction_share = 0.0

    # Exit reason breakdown
    by_reason: dict[str, list[dict[str, Any]]] = {}
    for t in trades:
        r_name = str(t.get("exit_reason") or "unknown")
        by_reason.setdefault(r_name, []).append(t)

    exit_reasons: dict[str, dict[str, Any]] = {}
    for reason in EXIT_REASON_ORDER:
        grp = by_reason.get(reason, [])
        if reason in CORE_EXIT_REASONS or grp:
            exit_reasons[reason] = {
                "count": len(grp),
                "share_pct": _pct_share(len(grp), n),
                "avg_r": round(_safe_mean([float(x.get("r_multiple") or 0.0) for x in grp]), 4) if grp else 0.0,
                "avg_gross_r": round(_safe_mean([float(x.get("gross_r") or 0.0) for x in grp]), 4) if grp else 0.0,
            }
    for reason, grp in sorted(by_reason.items()):
        if reason not in exit_reasons:
            exit_reasons[reason] = {
                "count": len(grp),
                "share_pct": _pct_share(len(grp), n),
                "avg_r": round(_safe_mean([float(x.get("r_multiple") or 0.0) for x in grp]), 4),
                "avg_gross_r": round(_safe_mean([float(x.get("gross_r") or 0.0) for x in grp]), 4),
            }

    # Stop distance % & cost % of stop
    stop_dists = [float(t.get("stop_distance_pct") or 0.0) for t in trades]
    cost_pcts = [float(t.get("cost_pct_of_stop") or 0.0) for t in trades]
    stop_distance_stats = {
        "avg_stop_distance_pct": round(_safe_mean(stop_dists), 3),
        "median_stop_distance_pct": round(_safe_median(stop_dists), 3),
        "avg_cost_pct_of_stop": round(_safe_mean(cost_pcts), 3),
        "median_cost_pct_of_stop": round(_safe_median(cost_pcts), 3),
    }

    # Bucketing by IDX tick size band
    tick_groups: dict[str, list[dict[str, Any]]] = {label: [] for label, _, _ in IDX_TICK_BANDS}
    for t in trades:
        lbl = str(t.get("tick_band") or "")
        if lbl in tick_groups:
            tick_groups[lbl].append(t)
    by_tick_band = {label: _summarize_bucket(tick_groups[label], n) for label, _, _ in IDX_TICK_BANDS}

    # Bucketing by 20D average turnover quartiles
    ref_turnovers = [float(x) for x in (universe_turnover_values or []) if float(x) > 0.0]
    if len(ref_turnovers) < 4:
        ref_turnovers = [float(t.get("avg_turnover_20d_idr") or 0.0) for t in trades if float(t.get("avg_turnover_20d_idr") or 0.0) > 0.0]

    q_buckets: dict[str, Any] = {}
    cutoffs_b: list[float] = []
    if ref_turnovers:
        q25, q50, q75 = [float(v) for v in np.quantile(ref_turnovers, [0.25, 0.50, 0.75])]
        cutoffs_b = [round(q25 / 1e9, 2), round(q50 / 1e9, 2), round(q75 / 1e9, 2)]
        q_defs = [
            ("Q1 (Lowest 25%)", lambda x: x <= q25),
            ("Q2 (25%-50%)", lambda x: q25 < x <= q50),
            ("Q3 (50%-75%)", lambda x: q50 < x <= q75),
            ("Q4 (Highest 25%)", lambda x: x > q75),
        ]
        for q_label, pred in q_defs:
            grp = [t for t in trades if pred(float(t.get("avg_turnover_20d_idr") or 0.0))]
            q_buckets[q_label] = _summarize_bucket(grp, n)

    # MFE & MAE in R
    mfes = [float(t.get("mfe_r") or 0.0) for t in trades]
    maes = [float(t.get("mae_r") or 0.0) for t in trades]
    excursion = {
        "avg_mfe_r": round(_safe_mean(mfes), 3),
        "median_mfe_r": round(_safe_median(mfes), 3),
        "avg_mae_r": round(_safe_mean(maes), 3),
        "median_mae_r": round(_safe_median(maes), 3),
        "winners_avg_mfe_r": round(_safe_mean([float(t.get("mfe_r") or 0.0) for t in wins]), 3),
        "losers_avg_mfe_r": round(_safe_mean([float(t.get("mfe_r") or 0.0) for t in losers]), 3),
        "losers_avg_mae_r": round(_safe_mean([float(t.get("mae_r") or 0.0) for t in losers]), 3),
    }

    return {
        "trade_count": n,
        "win_rate_pct": round(len(wins) / n * 100.0, 2),
        "avg_gross_r": round(avg_gross_r, 4),
        "total_gross_r": round(sum(gross_rs), 2),
        "avg_cost_r": round(avg_cost_r, 4),
        "total_cost_r": round(sum(cost_rs), 2),
        "avg_fee_r": round(_safe_mean(fee_rs), 4),
        "avg_slippage_r": round(_safe_mean(slip_rs), 4),
        "avg_net_r": round(avg_net_r, 4),
        "total_net_r": round(sum(net_rs), 2),
        "total_gross_pnl_idr": round(sum(gross_pnls), 2),
        "total_cost_idr": round(sum(cost_pnls), 2),
        "total_net_pnl_idr": round(sum(net_pnls), 2),
        "friction_share_of_loss_pct": friction_share,
        "exit_reasons": exit_reasons,
        "stop_distance": stop_distance_stats,
        "by_tick_band": by_tick_band,
        "turnover_quartiles": {"cutoffs_idr_b": cutoffs_b, "buckets": q_buckets},
        "excursion": excursion,
    }


def _baseline_spec_for_strategy(strategy: Strategy) -> dict[str, Any]:
    """Match ATR-based entry/stop/target/holding parameters of ``strategy`` without pattern filters."""
    if isinstance(strategy, Breakout20D):
        p = strategy.params
        return {
            "stop_atr_mult": float(p.stop_atr_mult),
            "entry_low_atr": float(p.entry_buffer_atr),
            "entry_high_atr": float(p.entry_buffer_atr),
            "target_r": float(p.secondary_target_r if p.use_trailing_stop else p.primary_target_r),
            "max_holding_days": int(p.max_holding_days),
            "min_rr": float(p.min_rr),
            "trailing_atr_mult": float(p.trailing_atr_mult) if p.use_trailing_stop else None,
            "atr_period": int(p.atr_period),
        }
    if isinstance(strategy, PullbackInUptrend):
        p = strategy.params
        return {
            # ATR-based stop mirroring typical pullback swing-low + 0.5 ATR stop risk while using same R & time stop
            "stop_atr_mult": 1.5,
            "entry_low_atr": float(p.entry_low_atr_buffer),
            "entry_high_atr": float(p.entry_high_atr_buffer),
            "target_r": float(p.target_r_multiple),
            "max_holding_days": int(p.max_holding_days),
            "min_rr": float(p.min_rr),
            "trailing_atr_mult": None,
            "atr_period": int(p.atr_period),
        }
    return {
        "stop_atr_mult": 1.5,
        "entry_low_atr": 0.20,
        "entry_high_atr": 0.20,
        "target_r": 2.0,
        "max_holding_days": 10,
        "min_rr": 1.5,
        "trailing_atr_mult": None,
        "atr_period": 14,
    }


class _RandomATRBaselineStrategy(Strategy):
    """Random-entry control using the exact same ATR stop/target construction, fees, and time stop."""

    name = "random_atr_baseline"
    display_name = "Random ATR Baseline"

    def __init__(
        self,
        *,
        seed: int,
        p_signal: float,
        stop_atr_mult: float,
        entry_low_atr: float,
        entry_high_atr: float,
        target_r: float,
        max_holding_days: int,
        min_rr: float = 1.5,
        trailing_atr_mult: float | None = None,
        atr_period: int = 14,
        precomputed_arrays: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self.p_signal = max(0.0, min(1.0, float(p_signal)))
        self.stop_atr_mult = float(stop_atr_mult)
        self.entry_low_atr = float(entry_low_atr)
        self.entry_high_atr = float(entry_high_atr)
        self.target_r = float(target_r)
        self.max_holding_days = int(max_holding_days)
        self.min_rr = float(min_rr)
        self.trailing_atr_mult = trailing_atr_mult
        self.atr_period = int(atr_period)
        self._precomputed_arrays = precomputed_arrays or {}

    def prepare_indicators(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cached = self._precomputed_arrays.get(id(df))
        if cached is not None:
            closes_arr, atr_arr = cached
        else:
            out = clean_ohlcv(df)
            if out.empty:
                empty = np.array([], dtype=float)
                return empty, empty, empty
            closes_arr = out["Close"].to_numpy(dtype=float)
            atr_arr = compute_atr(out, period=self.atr_period).to_numpy(dtype=float)
        u_arr = self._rng.random(len(closes_arr))
        return closes_arr, atr_arr, u_arr

    def evaluate_at(self, prepared_df: Any, idx: int) -> Signal | None:
        closes_arr, atr_arr, u_arr = prepared_df
        if idx < 0 or idx >= len(closes_arr) or u_arr[idx] >= self.p_signal:
            return None
        close = float(closes_arr[idx])
        atr_f = float(atr_arr[idx])
        if math.isnan(atr_f) or atr_f <= 0.0 or close <= 0.0:
            return None
        tick_floor = float(idx_tick_size(close))
        raw_entry_low = max(tick_floor, close - self.entry_low_atr * atr_f)
        raw_entry_high = max(raw_entry_low, close + self.entry_high_atr * atr_f)
        est_mid = 0.5 * (raw_entry_low + raw_entry_high)
        raw_stop = est_mid - self.stop_atr_mult * atr_f
        if raw_stop <= 0 or raw_stop >= raw_entry_low:
            return None
        est_risk = max(est_mid - raw_stop, tick_floor)
        raw_target = est_mid + self.target_r * est_risk

        sig = build_normalized_signal(
            strategy=self.name,
            display_name=self.display_name,
            entry_low=raw_entry_low,
            entry_high=raw_entry_high,
            stop_loss=raw_stop,
            target_price=raw_target,
            current_price=close,
            atr=atr_f,
            rationale=["Random entry baseline"],
            invalidation="Stop ATR",
            max_holding_days=self.max_holding_days,
            trailing_atr_mult=self.trailing_atr_mult,
        )
        if sig.stop_loss >= sig.entry_low or sig.risk_reward_ratio < self.min_rr:
            return None
        return sig


def run_random_baseline_for_split(
    strategy: Strategy,
    frames: dict[str, pd.DataFrame],
    *,
    config: BacktestConfig,
    signal_start_date: str | None,
    signal_end_date: str | None,
    raw_signals_emitted: int,
    eligible_bar_count: int,
    strategy_expectancy_r: float,
    n_seeds: int = 50,
    seed_offset: int = 1000,
    precomputed_env: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run ``n_seeds`` random-entry simulations on identical tickers, dates, stops/targets, and costs."""
    if n_seeds <= 0 or eligible_bar_count <= 0 or raw_signals_emitted <= 0:
        return {
            "n_seeds": 0,
            "p_signal": 0.0,
            "avg_trades": 0.0,
            "mean_expectancy_r": 0.0,
            "std_expectancy_r": 0.0,
            "min_expectancy_r": 0.0,
            "p5_expectancy_r": 0.0,
            "p25_expectancy_r": 0.0,
            "median_expectancy_r": 0.0,
            "p75_expectancy_r": 0.0,
            "p95_expectancy_r": 0.0,
            "max_expectancy_r": 0.0,
            "mean_gross_r": 0.0,
            "mean_cost_r": 0.0,
            "strategy_expectancy_r": round(strategy_expectancy_r, 4),
            "edge_vs_random_mean_r": round(strategy_expectancy_r, 4),
            "edge_vs_random_median_r": round(strategy_expectancy_r, 4),
            "percentile_rank_pct": 50.0,
        }

    env = precomputed_env if precomputed_env is not None else prepare_walk_forward_env(frames)
    p_signal = min(0.25, max(1e-4, float(raw_signals_emitted) / float(eligible_bar_count)))
    spec = _baseline_spec_for_strategy(strategy)

    atr_period = int(spec["atr_period"])
    precomputed_arrays: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for ticker, norm in env["clean_frames"].items():
        if atr_period == 14:
            arrs = env["arrays_by_ticker"][ticker]
            precomputed_arrays[id(norm)] = (arrs["Close"], arrs["ATR"])
        else:
            precomputed_arrays[id(norm)] = (
                norm["Close"].to_numpy(dtype=float),
                compute_atr(norm, period=atr_period).to_numpy(dtype=float),
            )

    exp_list: list[float] = []
    gross_list: list[float] = []
    cost_list: list[float] = []
    trade_counts: list[int] = []

    for i in range(n_seeds):
        seed_val = seed_offset + i
        rand_strat = _RandomATRBaselineStrategy(
            seed=seed_val,
            p_signal=p_signal,
            precomputed_arrays=precomputed_arrays,
            **spec,
        )
        res = run_walk_forward(
            [rand_strat],
            frames,
            config=config,
            signal_start_date=signal_start_date,
            signal_end_date=signal_end_date,
            precomputed_env=env,
        )
        trades = res.get("trades") or []
        trade_counts.append(len(trades))
        if trades:
            exp_list.append(float(res.get("expectancy_r") or 0.0))
            gross_list.append(_safe_mean([float(t.get("gross_r") or 0.0) for t in trades]))
            cost_list.append(_safe_mean([float(t.get("cost_r") or 0.0) for t in trades]))
        else:
            exp_list.append(0.0)
            gross_list.append(0.0)
            cost_list.append(0.0)

    arr = np.array(exp_list, dtype=float)
    mean_exp = float(np.mean(arr))
    med_exp = float(np.median(arr))
    pct_rank = float(np.mean(arr <= strategy_expectancy_r) * 100.0)

    return {
        "n_seeds": int(n_seeds),
        "p_signal": round(p_signal, 5),
        "avg_trades": round(_safe_mean([float(x) for x in trade_counts]), 1),
        "mean_expectancy_r": round(mean_exp, 4),
        "std_expectancy_r": round(float(np.std(arr)), 4),
        "min_expectancy_r": round(float(np.min(arr)), 4),
        "p5_expectancy_r": round(float(np.quantile(arr, 0.05)), 4),
        "p25_expectancy_r": round(float(np.quantile(arr, 0.25)), 4),
        "median_expectancy_r": round(med_exp, 4),
        "p75_expectancy_r": round(float(np.quantile(arr, 0.75)), 4),
        "p95_expectancy_r": round(float(np.quantile(arr, 0.95)), 4),
        "max_expectancy_r": round(float(np.max(arr)), 4),
        "mean_gross_r": round(_safe_mean(gross_list), 4),
        "mean_cost_r": round(_safe_mean(cost_list), 4),
        "strategy_expectancy_r": round(strategy_expectancy_r, 4),
        "edge_vs_random_mean_r": round(strategy_expectancy_r - mean_exp, 4),
        "edge_vs_random_median_r": round(strategy_expectancy_r - med_exp, 4),
        "percentile_rank_pct": round(pct_rank, 1),
    }


def _build_strategy_conclusion(
    strategy_name: str,
    split_reports: dict[str, dict[str, Any]],
) -> str:
    oos = split_reports.get("out_of_sample") or {}
    diag = oos.get("diagnostics") or {}
    rand = oos.get("random_baseline") or {}
    n = int(diag.get("trade_count") or 0)
    if n == 0:
        return f"`{strategy_name}` produced 0 out-of-sample trades, so no statistical conclusion can be drawn."

    gross_r = float(diag.get("avg_gross_r") or 0.0)
    cost_r = float(diag.get("avg_cost_r") or 0.0)
    net_r = float(diag.get("avg_net_r") or 0.0)
    fric_pct = float(diag.get("friction_share_of_loss_pct") or 0.0)
    rand_mean = float(rand.get("mean_expectancy_r") or 0.0)
    rand_med = float(rand.get("median_expectancy_r") or 0.0)
    pct_rank = float(rand.get("percentile_rank_pct") or 50.0)
    edge_mean = float(rand.get("edge_vs_random_mean_r") or 0.0)

    beats_random = (
        f"beats the {rand.get('n_seeds', 0)}-seed random-entry baseline (OOS {net_r:+.3f}R vs random mean {rand_mean:+.3f}R / median {rand_med:+.3f}R, {pct_rank:.0f}th percentile, diff {edge_mean:+.3f}R)"
        if edge_mean > 0
        else f"does NOT beat random entry out-of-sample (OOS {net_r:+.3f}R vs random mean {rand_mean:+.3f}R / median {rand_med:+.3f}R, {pct_rank:.0f}th percentile, diff {edge_mean:+.3f}R)"
    )

    if net_r < 0 and gross_r > 0:
        cause = f"Friction exceeds the thin pre-cost edge: avg gross {gross_r:+.3f}R minus {cost_r:.3f}R friction yields {net_r:+.3f}R (friction explains 100% of the net loss)."
    elif net_r < 0:
        cause = (
            f"Pre-cost signal itself loses money: avg gross {gross_r:+.3f}R (negative before any costs) and avg cost {cost_r:.3f}R/trade "
            f"(~{fric_pct:.1f}% of the net {net_r:+.3f}R loss) pushes expectancy further down."
        )
    else:
        cause = f"Net expectancy is positive ({net_r:+.3f}R after {cost_r:.3f}R friction)."

    return f"`{strategy_name}` (OOS {n} trades) {beats_random}. {cause}"


def run_diagnostics_suite(
    strategies: list[Strategy],
    frames: dict[str, pd.DataFrame],
    config: BacktestConfig | None = None,
    universe: str = "IDX80",
    period: str = "5y",
    baseline_seeds: int = 50,
    save_summaries: bool = True,
    summaries_dir: Path | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Run untuned backtests, deep failure diagnostics, and random-entry baselines across all strategies."""
    cfg = config or BacktestConfig()
    env = prepare_walk_forward_env(frames)
    active_start, is_end, oos_start, overall_end = _compute_split_dates(
        env["clean_frames"],
        cfg.in_sample_ratio,
        already_normalized=True,
    )

    is_turnovers = _extract_universe_turnovers(env["clean_frames"], active_start, is_end, already_normalized=True)
    oos_turnovers = _extract_universe_turnovers(env["clean_frames"], oos_start, overall_end, already_normalized=True)

    strategy_outputs: dict[str, Any] = {}
    conclusions: dict[str, str] = {}

    for idx, strat in enumerate(strategies):
        rep = run_backtest(
            [strat],
            frames,
            config=cfg,
            universe=universe,
            strategy_key=strat.name,
            period=period,
            is_tuned=False,
            precomputed_env=env,
        )
        if save_summaries:
            save_backtest_json(rep, data_dir=data_dir)
            save_backtest_summary(rep, summaries_dir=summaries_dir)

        split_diag: dict[str, Any] = {}
        for split_key, s_start, s_end, uni_to, s_off in (
            ("in_sample", active_start, is_end, is_turnovers, 1000 + idx * 500),
            ("out_of_sample", oos_start, overall_end, oos_turnovers, 2000 + idx * 500),
        ):
            split_res = rep.get(split_key) or {}
            trades = split_res.get("trades") or []
            diag = compute_trade_diagnostics(trades, universe_turnover_values=uni_to)
            rand_base = run_random_baseline_for_split(
                strat,
                frames,
                config=cfg,
                signal_start_date=s_start,
                signal_end_date=s_end,
                raw_signals_emitted=int(split_res.get("raw_signals_emitted") or len(trades)),
                eligible_bar_count=int(split_res.get("eligible_bar_count") or 0),
                strategy_expectancy_r=float(split_res.get("expectancy_r") or 0.0),
                n_seeds=baseline_seeds,
                seed_offset=s_off,
                precomputed_env=env,
            )
            split_diag[split_key] = {
                "window_start": s_start or "",
                "window_end": s_end or "",
                "profit_factor": split_res.get("profit_factor"),
                "max_drawdown_pct": split_res.get("max_drawdown_pct", 0.0),
                "total_return_pct": split_res.get("total_return_pct", 0.0),
                "avg_holding_days": split_res.get("avg_holding_days", 0.0),
                "diagnostics": diag,
                "random_baseline": rand_base,
            }

        strategy_outputs[strat.name] = {
            "display_name": strat.display_name,
            "split": rep.get("split"),
            "in_sample": split_diag["in_sample"],
            "out_of_sample": split_diag["out_of_sample"],
        }
        conclusions[strat.name] = _build_strategy_conclusion(strat.name, split_diag)

    weaknesses = [
        "Survivorship bias: IDX80_UNIVERSE reflects current constituents (~81 liquid tickers); historical demoted, suspended, FCA, or delisted names from 2021-2026 are absent.",
        "Yahoo Finance .JK data quality: free daily feeds can miss corporate-action adjustments (splits, bonus shares, rights issues) or emit noisy zero-volume/auction Open bars.",
        "Daily OHLC execution limits: stop-first and Open == High == Low ARA/ARB lock checks approximate, but do not model, order-book queue priority, partial fills, or 2022-2023 asymmetric ARB regimes.",
        "Random-baseline stop approximation: PullbackInUptrend uses swing-low stops (varying per setup) while its random-entry baseline uses fixed 1.5x ATR stops so stop widths are comparable rather than identical structural pivots.",
    ]

    now_wib = datetime.now(WIB)
    report = {
        "schema_version": "1.0",
        "kind": "diagnostics",
        "generated_at": now_wib.isoformat(),
        "as_of": overall_end or now_wib.strftime("%Y-%m-%d"),
        "universe": universe.upper(),
        "period": period,
        "is_tuned": False,
        "baseline_seeds": int(baseline_seeds),
        "config": asdict(cfg),
        "split": {
            "in_sample_ratio": cfg.in_sample_ratio,
            "active_start": active_start,
            "in_sample_end": is_end,
            "out_of_sample_start": oos_start,
            "end": overall_end,
        },
        "strategies": strategy_outputs,
        "conclusions": conclusions,
        "weaknesses": weaknesses,
    }
    return sanitize_json(report)


def save_diagnostics_json(
    diag_report: dict[str, Any],
    data_dir: Path | None = None,
    run_date: str | None = None,
) -> Path:
    """Write diagnostics report to ``data/backtests/diagnostics_<date>.json``."""
    out_dir = (data_dir or DEFAULT_DATA_DIR) / "backtests"
    out_dir.mkdir(parents=True, exist_ok=True)
    dt_str = run_date or datetime.now(WIB).strftime("%Y-%m-%d")
    out_path = out_dir / f"diagnostics_{dt_str}.json"
    out_path.write_text(json.dumps(sanitize_json(diag_report), indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def format_diagnostics_markdown(diag_report: dict[str, Any]) -> str:
    """Format full Markdown failure-mode diagnostic tables and conclusions."""
    split = diag_report.get("split") or {}
    lines = [
        f"# Backtest Failure-Mode Diagnostics (`{diag_report.get('universe', 'IDX80')}`, `{diag_report.get('period', '5y')}`, {diag_report.get('baseline_seeds', 50)}-seed random baseline)",
        "",
        f"- **In-Sample (60%):** `{split.get('active_start')}` -> `{split.get('in_sample_end')}` | **Out-of-Sample (40%):** `{split.get('out_of_sample_start')}` -> `{split.get('end')}` | **Untuned:** `is_tuned=False`",
        "",
        "## 1. Gross vs Net Expectancy, Friction & Random-Entry Baseline",
        "| Strategy | Split | Trades | Win Rate | Gross R | Cost R (Fee+Slip) | Net R | Total Gross R | Total Cost R | Total Net R | Random Mean ± Std (Med) | Strat vs Rand | %ile |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]

    strategies_map = diag_report.get("strategies") or {}
    for s_name, s_obj in strategies_map.items():
        for label, s_key in (("In-Sample", "in_sample"), ("Out-of-Sample", "out_of_sample")):
            blk = s_obj.get(s_key) or {}
            d = blk.get("diagnostics") or {}
            rb = blk.get("random_baseline") or {}
            rand_str = f"{rb.get('mean_expectancy_r', 0.0):+.3f} ± {rb.get('std_expectancy_r', 0.0):.3f} ({rb.get('median_expectancy_r', 0.0):+.3f})"
            lines.append(
                f"| `{s_name}` | {label} | {d.get('trade_count', 0)} | {d.get('win_rate_pct', 0.0):.1f}% | "
                f"{d.get('avg_gross_r', 0.0):+.3f}R | {d.get('avg_cost_r', 0.0):.3f}R | {d.get('avg_net_r', 0.0):+.3f}R | "
                f"{d.get('total_gross_r', 0.0):+.1f}R | {d.get('total_cost_r', 0.0):.1f}R | {d.get('total_net_r', 0.0):+.1f}R | "
                f"{rand_str} | {rb.get('edge_vs_random_mean_r', 0.0):+.3f}R | {rb.get('percentile_rank_pct', 0.0):.0f}% |"
            )

    for s_name, s_obj in strategies_map.items():
        lines.extend(["", f"## 2. Detailed Breakdown: `{s_name}`"])

        lines.extend([
            "### Stop Distance, Friction Share & Excursion (MFE / MAE)",
            "| Split | Avg Stop % | Med Stop % | Avg Cost / Stop | Friction Share of Loss | Avg MFE (Med) | Avg MAE (Med) | Win MFE | Loss MFE / MAE |",
            "|---|---:|---:|---:|---:|---|---|---|---|",
        ])
        for label, s_key in (("In-Sample", "in_sample"), ("Out-of-Sample", "out_of_sample")):
            d = (s_obj.get(s_key) or {}).get("diagnostics") or {}
            sd = d.get("stop_distance") or {}
            ex = d.get("excursion") or {}
            lines.append(
                f"| {label} | {sd.get('avg_stop_distance_pct', 0.0):.2f}% | {sd.get('median_stop_distance_pct', 0.0):.2f}% | "
                f"{sd.get('avg_cost_pct_of_stop', 0.0):.2f}% | {d.get('friction_share_of_loss_pct', 0.0):.1f}% | "
                f"{ex.get('avg_mfe_r', 0.0):+.2f}R ({ex.get('median_mfe_r', 0.0):+.2f}R) | "
                f"{ex.get('avg_mae_r', 0.0):.2f}R ({ex.get('median_mae_r', 0.0):.2f}R) | "
                f"{ex.get('winners_avg_mfe_r', 0.0):+.2f}R | {ex.get('losers_avg_mfe_r', 0.0):+.2f}R / {ex.get('losers_avg_mae_r', 0.0):.2f}R |"
            )

        lines.extend([
            "",
            "### Exit Reason Breakdown",
            "| Split | Reason | Count | Share % | Avg Gross R | Avg Net R |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for label, s_key in (("In-Sample", "in_sample"), ("Out-of-Sample", "out_of_sample")):
            er = ((s_obj.get(s_key) or {}).get("diagnostics") or {}).get("exit_reasons") or {}
            for reason, rm in er.items():
                lines.append(
                    f"| {label} | `{reason}` | {rm.get('count', 0)} | {rm.get('share_pct', 0.0):.1f}% | "
                    f"{rm.get('avg_gross_r', 0.0):+.3f}R | {rm.get('avg_r', 0.0):+.3f}R |"
                )

        lines.extend([
            "",
            "### IDX Tick Size Band Breakdown",
            "| Split | Tick Band | Trades | Share % | Win Rate | Avg Gross R | Avg Net R | Avg Stop % | Cost / Stop |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for label, s_key in (("In-Sample", "in_sample"), ("Out-of-Sample", "out_of_sample")):
            tb = ((s_obj.get(s_key) or {}).get("diagnostics") or {}).get("by_tick_band") or {}
            for band, bm in tb.items():
                lines.append(
                    f"| {label} | {band} | {bm.get('count', 0)} | {bm.get('share_pct', 0.0):.1f}% | "
                    f"{bm.get('win_rate_pct', 0.0):.1f}% | {bm.get('avg_gross_r', 0.0):+.3f}R | "
                    f"{bm.get('avg_r', 0.0):+.3f}R | {bm.get('avg_stop_distance_pct', 0.0):.2f}% | "
                    f"{bm.get('avg_cost_pct_of_stop', 0.0):.2f}% |"
                )

        lines.extend([
            "",
            "### 20D Average Turnover Quartile Breakdown",
            "| Split | Turnover Quartile | Trades | Share % | Win Rate | Avg Gross R | Avg Net R |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for label, s_key in (("In-Sample", "in_sample"), ("Out-of-Sample", "out_of_sample")):
            tq = (((s_obj.get(s_key) or {}).get("diagnostics") or {}).get("turnover_quartiles") or {}).get("buckets") or {}
            for q_lbl, qm in tq.items():
                lines.append(
                    f"| {label} | {q_lbl} | {qm.get('count', 0)} | {qm.get('share_pct', 0.0):.1f}% | "
                    f"{qm.get('win_rate_pct', 0.0):.1f}% | {qm.get('avg_gross_r', 0.0):+.3f}R | {qm.get('avg_r', 0.0):+.3f}R |"
                )

    lines.extend(["", "## 3. Plain-Language Conclusion"])
    for s_name, c_txt in (diag_report.get("conclusions") or {}).items():
        lines.append(f"- {c_txt}")

    lines.extend(["", "## 4. Honest Weaknesses & Methodological Limits"])
    for w in diag_report.get("weaknesses") or []:
        lines.append(f"- {w}")

    return "\n".join(lines)
