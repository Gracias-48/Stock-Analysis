"""Walk-forward backtest engine for deterministic IDX strategies."""

from __future__ import annotations

from backtest.cache import load_cached_frames
from backtest.diagnostics import (
    compute_trade_diagnostics,
    format_diagnostics_markdown,
    run_diagnostics_suite,
    run_random_baseline_for_split,
    save_diagnostics_json,
)
from backtest.engine import (
    BacktestConfig,
    ClosedTrade,
    IDX_TICK_BANDS,
    apply_buy_slippage,
    apply_sell_slippage,
    classify_idx_tick_band,
    format_backtest_markdown,
    idx_ara_arb_limits,
    load_latest_backtest_stats,
    prepare_walk_forward_env,
    run_backtest,
    run_parameter_sweep,
    run_walk_forward,
    save_backtest_json,
    save_backtest_summary,
)

__all__ = [
    "BacktestConfig",
    "ClosedTrade",
    "IDX_TICK_BANDS",
    "apply_buy_slippage",
    "apply_sell_slippage",
    "classify_idx_tick_band",
    "compute_trade_diagnostics",
    "format_backtest_markdown",
    "format_diagnostics_markdown",
    "idx_ara_arb_limits",
    "load_cached_frames",
    "load_latest_backtest_stats",
    "run_backtest",
    "run_diagnostics_suite",
    "run_parameter_sweep",
    "run_random_baseline_for_split",
    "run_walk_forward",
    "save_backtest_json",
    "save_backtest_summary",
    "save_diagnostics_json",
]
