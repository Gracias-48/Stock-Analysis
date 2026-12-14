"""CLI entry point: ``python -m backtest --strategy pullback --universe idx80``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from backtest.cache import load_cached_frames
from backtest.diagnostics import (
    format_diagnostics_markdown,
    run_diagnostics_suite,
    save_diagnostics_json,
)
from backtest.engine import (
    BacktestConfig,
    format_backtest_markdown,
    run_backtest,
    run_parameter_sweep,
    save_backtest_json,
    save_backtest_summary,
)
from idx_scanner import resolve_universe_tickers
from strategies import resolve_strategies

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    stream=sys.stdout,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Walk-forward IDX backtest engine & diagnostics")
    parser.add_argument(
        "--strategy",
        default="",
        help="Strategy name/alias (pullback, breakout, all; default pullback, or all with --diagnostics)",
    )
    parser.add_argument(
        "--universe",
        default="idx80",
        choices=["idx80", "lq45"],
        help="Stock universe when --symbols is omitted",
    )
    parser.add_argument("--symbols", default="", help="Comma-separated custom IDX tickers")
    parser.add_argument("--period", default="5y", help="Yahoo Finance history period (default: 5y)")
    parser.add_argument("--slippage-ticks", type=int, default=1, help="Slippage per fill in BEI ticks (default: 1)")
    parser.add_argument("--is-ratio", type=float, default=0.60, help="In-sample chronological ratio (default: 0.60)")
    parser.add_argument("--no-ara-arb", action="store_true", help="Disable BEI ARA/ARB lock simulation")
    parser.add_argument("--sweep", action="store_true", help="Run In-Sample parameter sweep (marks output as tuned)")
    parser.add_argument("--diagnostics", action="store_true", help="Run full failure-mode diagnostics & random baseline")
    parser.add_argument("--baseline-seeds", type=int, default=50, help="Random baseline seeds per split (default: 50)")
    parser.add_argument("--refresh-cache", action="store_true", help="Ignore disk cache and re-download Yahoo Finance OHLCV")
    parser.add_argument("--data-dir", default="", help="Output directory override (default: data/)")
    parser.add_argument("--summaries-dir", default="", help="Tracked summary directory override (default: backtest_summaries/)")
    parser.add_argument("--no-save-summary", action="store_true", help="Do not overwrite tracked backtest_summaries/*.json")
    parser.add_argument("--json", action="store_true", help="Print full JSON report to stdout")
    args = parser.parse_args(argv)

    strat_arg = args.strategy.strip() or ("all" if args.diagnostics else "pullback")
    strategies = resolve_strategies(strat_arg)
    custom_syms = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    tickers = resolve_universe_tickers(universe=args.universe, symbols=custom_syms)
    uni_label = "CUSTOM" if custom_syms else args.universe.upper()

    frames = load_cached_frames(tickers, period=args.period, refresh=args.refresh_cache)
    cfg = BacktestConfig(
        slippage_ticks=max(0, args.slippage_ticks),
        enable_ara_arb=not args.no_ara_arb,
        in_sample_ratio=args.is_ratio,
    )

    data_dir = Path(args.data_dir) if args.data_dir else None
    summaries_dir = Path(args.summaries_dir) if args.summaries_dir else None
    allow_summary = (not args.no_save_summary) and (not custom_syms or bool(args.summaries_dir))

    if args.diagnostics:
        if args.sweep:
            raise ValueError("--diagnostics cannot be combined with --sweep.")
        diag_report = run_diagnostics_suite(
            strategies,
            frames,
            config=cfg,
            universe=uni_label,
            period=args.period,
            baseline_seeds=max(1, args.baseline_seeds),
            save_summaries=allow_summary,
            summaries_dir=summaries_dir,
            data_dir=data_dir,
        )
        out_path = save_diagnostics_json(diag_report, data_dir=data_dir)
        if args.json:
            print(json.dumps(diag_report, indent=2, ensure_ascii=False))
        else:
            print(format_diagnostics_markdown(diag_report))
            print(f"\nSaved diagnostics JSON -> {out_path}")
        return 0

    if args.sweep:
        if len(strategies) != 1:
            raise ValueError("--sweep requires a single strategy (e.g. --strategy pullback or --strategy breakout).")
        report = run_parameter_sweep(strategies[0], frames, config=cfg, universe=uni_label, period=args.period)
    else:
        s_key = strategies[0].name if len(strategies) == 1 else "all"
        report = run_backtest(strategies, frames, config=cfg, universe=uni_label, strategy_key=s_key, period=args.period)

    out_path = save_backtest_json(report, data_dir=data_dir)
    if not args.sweep and allow_summary:
        save_backtest_summary(report, summaries_dir=summaries_dir)

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_backtest_markdown(report))
        print(f"\nSaved JSON report -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
