"""Walk-forward backtest engine for deterministic IDX strategies."""

from __future__ import annotations

from backtest.cache import load_cached_frames
from backtest.engine import (
    BacktestConfig,
    ClosedTrade,
    apply_buy_slippage,
    apply_sell_slippage,
    format_backtest_markdown,
    idx_ara_arb_limits,
    load_latest_backtest_stats,
    run_backtest,
    run_parameter_sweep,
    run_walk_forward,
    save_backtest_json,
)

__all__ = [
    "BacktestConfig",
    "ClosedTrade",
    "apply_buy_slippage",
    "apply_sell_slippage",
    "format_backtest_markdown",
    "idx_ara_arb_limits",
    "load_cached_frames",
    "load_latest_backtest_stats",
    "run_backtest",
    "run_parameter_sweep",
    "run_walk_forward",
    "save_backtest_json",
]
