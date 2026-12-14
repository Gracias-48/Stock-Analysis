"""Rule-based deterministic trading strategies and registry for IDX equities."""

from __future__ import annotations

from strategies.base import Signal, Strategy, build_normalized_signal
from strategies.breakout import Breakout20D, BreakoutParams
from strategies.levels import (
    clean_ohlcv,
    compute_atr,
    compute_rsi,
    compute_sma,
    high_20d,
    high_55d,
    nearest_support_resistance,
    rolling_high,
    rolling_low,
    swing_highs,
    swing_lows,
    volume_ratio,
)
from strategies.pullback import PullbackInUptrend, PullbackParams

STRATEGY_REGISTRY: dict[str, type[Strategy]] = {
    PullbackInUptrend.name: PullbackInUptrend,
    Breakout20D.name: Breakout20D,
}

STRATEGY_ALIASES: dict[str, str] = {
    "pullback": PullbackInUptrend.name,
    "pullback_uptrend": PullbackInUptrend.name,
    "pullbackinuptrend": PullbackInUptrend.name,
    "breakout": Breakout20D.name,
    "breakout_20d": Breakout20D.name,
    "breakout20d": Breakout20D.name,
}


def get_registered_strategies() -> list[Strategy]:
    """Instantiate all registered strategies with default parameters."""
    return [cls() for cls in STRATEGY_REGISTRY.values()]


def resolve_strategies(name: str = "all") -> list[Strategy]:
    """Resolve CLI/config strategy selector (alias, canonical name, or 'all')."""
    key = (name or "all").strip().lower()
    if key == "all":
        return get_registered_strategies()
    canonical = STRATEGY_ALIASES.get(key)
    if canonical and canonical in STRATEGY_REGISTRY:
        return [STRATEGY_REGISTRY[canonical]()]
    valid = sorted(set(STRATEGY_ALIASES.keys()) | {"all"})
    raise ValueError(f"Unknown strategy {name!r}. Choose from: {', '.join(valid)}")


__all__ = [
    "Breakout20D",
    "BreakoutParams",
    "PullbackInUptrend",
    "PullbackParams",
    "STRATEGY_ALIASES",
    "STRATEGY_REGISTRY",
    "Signal",
    "Strategy",
    "build_normalized_signal",
    "clean_ohlcv",
    "compute_atr",
    "compute_rsi",
    "compute_sma",
    "get_registered_strategies",
    "high_20d",
    "high_55d",
    "nearest_support_resistance",
    "resolve_strategies",
    "rolling_high",
    "rolling_low",
    "swing_highs",
    "swing_lows",
    "volume_ratio",
]
