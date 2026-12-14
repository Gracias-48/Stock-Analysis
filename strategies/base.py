"""Strategy interface, normalized Signal model, and registry helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from idx_quant import snap_to_idx_tick, validate_and_normalize_plan
from strategies.levels import clean_ohlcv


@dataclass
class Signal:
    """Normalized deterministic trading signal anchored to IDX ticks and R:R math."""

    strategy: str
    display_name: str
    entry_low: float
    entry_high: float
    stop_loss: float
    target_price: float
    rationale: list[str]
    invalidation: str
    max_holding_days: int
    entry_mid: float = 0.0
    entry_range: str = ""
    risk_reward_ratio: float = 0.0
    secondary_target_price: float | None = None
    trailing_atr_mult: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize signal to a plain JSON-safe dictionary."""
        return asdict(self)


def build_normalized_signal(
    *,
    strategy: str,
    display_name: str,
    entry_low: float,
    entry_high: float,
    stop_loss: float,
    target_price: float,
    current_price: float | None,
    atr: float | None,
    rationale: list[str],
    invalidation: str,
    max_holding_days: int,
    secondary_target_price: float | None = None,
    trailing_atr_mult: float | None = None,
    meta: dict[str, Any] | None = None,
) -> Signal:
    """Normalize raw strategy levels via ``idx_quant.validate_and_normalize_plan``."""
    norm = validate_and_normalize_plan(
        entry_low=float(entry_low),
        entry_high=float(entry_high),
        target_price=float(target_price),
        stop_loss=float(stop_loss),
        current_price=current_price,
        atr=atr,
    )

    sec_tp: float | None = None
    if secondary_target_price is not None and secondary_target_price > 0:
        snapped_sec = snap_to_idx_tick(float(secondary_target_price), "nearest")
        if snapped_sec >= norm["target_price"]:
            sec_tp = snapped_sec

    return Signal(
        strategy=strategy,
        display_name=display_name,
        entry_low=norm["entry_low"],
        entry_high=norm["entry_high"],
        stop_loss=norm["stop_loss"],
        target_price=norm["target_price"],
        rationale=list(rationale),
        invalidation=invalidation,
        max_holding_days=int(max_holding_days),
        entry_mid=norm["entry_mid"],
        entry_range=norm["entry_range"],
        risk_reward_ratio=norm["risk_reward_ratio"],
        secondary_target_price=sec_tp,
        trailing_atr_mult=trailing_atr_mult,
        meta=dict(meta or {}),
    )


class Strategy(ABC):
    """Abstract base class for rule-based IDX trading strategies."""

    name: str = ""
    display_name: str = ""
    params: Any = None

    def prepare_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Precompute causal indicator columns once for walk-forward evaluation."""
        return clean_ohlcv(df)

    @abstractmethod
    def evaluate_at(self, prepared_df: pd.DataFrame, idx: int) -> Signal | None:
        """Evaluate bar ``idx`` using only data at or before index ``idx``."""

    def evaluate(self, df: pd.DataFrame) -> Signal | None:
        """Evaluate the latest completed bar of ``df`` without lookahead."""
        prepared = self.prepare_indicators(df)
        if prepared.empty:
            return None
        return self.evaluate_at(prepared, len(prepared) - 1)

    def nearest_trigger_hint(self, df: pd.DataFrame) -> str | None:
        """Optional Indonesian description of what price action would trigger this setup."""
        return None
