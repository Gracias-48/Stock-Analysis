#!/usr/bin/env python3
"""
idx_quant.py - Quantitative Guardrails, BEI Rules, Swing Time Machine & News Tagging.

Adapts deterministic concepts from Jakeschincariol/day-trader-skill to the
Indonesia Stock Exchange (BEI / IDX):
- BEI Tick Size ("Fraksi Harga") validation & conservative stop rounding
- IDX Lot Position Sizer (1 lot = 100 shares) with fee & risk-cap guardrails
- Risk Gatekeeper (PASS / BLOCK checks)
- IDX Swing Time Machine (10,000x Monte Carlo daily-ratio replay + historical setup backtest)
- Indonesian capital-market news keyword tagging
- Shared Telegram Markdown-safe chunked delivery
"""

from __future__ import annotations

import logging
import math
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pandas as pd

log = logging.getLogger("idx_quant")

HTTP_TIMEOUT = 20
TELEGRAM_MAX_LEN = 4000
DEFAULT_BUDGET_IDR = 100_000_000.0
DEFAULT_SEED = 19
DEFAULT_HORIZON_DAYS = 15
DEFAULT_REPLAYS = 10_000


# --------------------------------------------------------------------------- #
# BEI Tick Size ("Fraksi Harga") & Price Helpers
# --------------------------------------------------------------------------- #
def is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not math.isnan(value) and not math.isinf(value)


def idx_tick_size(price: float) -> int:
    """Official IDX regular-board tick size (Fraksi Harga BEI)."""
    p = float(price)
    if p < 200:
        return 1
    if p < 500:
        return 2
    if p < 2000:
        return 5
    if p < 5000:
        return 10
    return 25


def snap_to_idx_tick(price: float, mode: Literal["nearest", "floor", "ceil"] = "nearest") -> float:
    """Snap any float price to a valid IDX tick."""
    p = max(1.0, float(price))
    tick = idx_tick_size(p)
    if mode == "floor":
        snapped = math.floor(p / tick) * tick
        return float(max(1, snapped))
    if mode == "ceil":
        snapped = math.ceil(p / tick) * tick
        return float(max(1, snapped))
    snapped = round(p / tick) * tick
    return float(max(1, snapped))


def parse_budget_str(raw: str | float | int | None) -> float | None:
    """Parse flexible Indonesian/numeric capital inputs like '50jt', '100m', '25.000.000'."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw) if is_num(raw) and raw > 0 else None

    s = str(raw).strip().lower()
    if not s:
        return None
    s = s.replace("rp", "").replace("idr", "").replace(" ", "")

    multiplier = 1.0
    for suffix, mult in (("miliar", 1e9), ("milyar", 1e9), ("b", 1e9),
                         ("juta", 1e6), ("jt", 1e6), ("m", 1e6),
                         ("ribu", 1e3), ("rb", 1e3), ("k", 1e3)):
        if s.endswith(suffix):
            multiplier = mult
            s = s[: -len(suffix)].strip()
            break

    # Handle thousand separators vs decimals carefully
    if multiplier == 1.0:
        if re.fullmatch(r"\d+\.\d{1,2}", s):
            s_clean = s
        elif re.fullmatch(r"\d+,\d{1,2}", s):
            s_clean = s.replace(",", ".")
        else:
            s_clean = s.replace(".", "").replace(",", "")
    else:
        # e.g. "50.5jt" or "50,5jt" -> 50.5 * 1e6
        if "," in s and "." not in s:
            s_clean = s.replace(",", ".")
        elif "." in s and "," in s:
            s_clean = s.replace(".", "").replace(",", ".")
        else:
            s_clean = s

    try:
        val = float(s_clean) * multiplier
    except ValueError:
        return None
    return val if is_num(val) and val > 0 else None


# --------------------------------------------------------------------------- #
# Position Sizing & Risk Gatekeeper
# --------------------------------------------------------------------------- #
@dataclass
class RiskConfig:
    budget_idr: float = DEFAULT_BUDGET_IDR
    max_risk_pct: float = 1.0          # Max 1% equity loss per trade
    max_position_pct: float = 25.0     # Max 25% of portfolio in single stock
    cash_buffer_pct: float = 10.0      # Keep 10% cash reserve
    min_reward_risk: float = 1.5       # Minimum acceptable R:R
    buy_fee_pct: float = 0.15          # Typical IDX retail buy fee + VAT/levy
    sell_fee_pct: float = 0.25         # Typical IDX retail sell fee + PPh 0.1%
    is_custom_budget: bool = False


def resolve_risk_config(budget_override: str | float | None = None,
                        max_risk_pct: float | None = None) -> RiskConfig:
    """Resolve RiskConfig from CLI/Telegram override -> ENV -> default benchmark."""
    parsed = parse_budget_str(budget_override)
    is_custom = parsed is not None
    if parsed is None:
        env_b = parse_budget_str(os_getenv_safe("PORTFOLIO_BUDGET_IDR"))
        if env_b is not None:
            parsed = env_b
            is_custom = True

    risk_pct = max_risk_pct
    if risk_pct is None:
        env_r = os_getenv_safe("MAX_RISK_PCT")
        try:
            risk_pct = float(env_r) if env_r else 1.0
        except ValueError:
            risk_pct = 1.0

    return RiskConfig(
        budget_idr=parsed if parsed else DEFAULT_BUDGET_IDR,
        max_risk_pct=max(0.1, min(10.0, risk_pct)),
        is_custom_budget=is_custom,
    )


def os_getenv_safe(key: str) -> str:
    import os
    return os.getenv(key, "").strip()


def validate_and_normalize_plan(entry_low: float, entry_high: float,
                                target_price: float, stop_loss: float,
                                current_price: float | None = None,
                                atr: float | None = None) -> dict[str, Any]:
    """Deterministically enforce BEI ticks, price ordering, and exact R:R after LLM output."""
    el = snap_to_idx_tick(min(entry_low, entry_high), "floor")
    eh = snap_to_idx_tick(max(entry_low, entry_high), "nearest")
    if eh < el:
        eh = el

    entry_mid = snap_to_idx_tick((el + eh) / 2.0, "nearest")
    if is_num(current_price) and current_price > 0:
        ref_price = float(current_price)
    else:
        ref_price = entry_mid

    # Conservative floor on stop-loss
    sl = snap_to_idx_tick(stop_loss, "floor")
    if sl >= el or sl <= 0:
        fallback_dist = float(atr) * 1.2 if is_num(atr) and atr > 0 else entry_mid * 0.04
        sl = snap_to_idx_tick(max(1.0, min(el, ref_price) - fallback_dist), "floor")
        if sl >= el:
            sl = snap_to_idx_tick(max(1.0, el - idx_tick_size(el)), "floor")

    risk_per_share = max(entry_mid - sl, float(idx_tick_size(entry_mid)))

    # Ensure target is strictly above entry_high
    tp = snap_to_idx_tick(target_price, "nearest")
    if tp <= eh:
        tp = snap_to_idx_tick(entry_mid + (2.0 * risk_per_share), "nearest")
        if tp <= eh:
            tp = snap_to_idx_tick(eh + idx_tick_size(eh) * 2, "ceil")

    reward_per_share = max(tp - entry_mid, 1.0)
    rr_ratio = round(reward_per_share / risk_per_share, 2)

    return {
        "entry_low": el,
        "entry_high": eh,
        "entry_mid": entry_mid,
        "entry_range": f"Rp {el:,.0f} - Rp {eh:,.0f}" if el != eh else f"Rp {el:,.0f}",
        "target_price": tp,
        "stop_loss": sl,
        "risk_per_share": risk_per_share,
        "reward_per_share": reward_per_share,
        "risk_reward_ratio": rr_ratio,
        "tick_entry": idx_tick_size(entry_mid),
        "tick_stop": idx_tick_size(sl),
    }


def size_idx_position(entry_price: float, stop_loss: float, target_price: float,
                      current_price: float | None = None,
                      config: RiskConfig | None = None) -> dict[str, Any]:
    """Calculate IDX Lot sizing (1 lot = 100 shares) and run Risk Gatekeeper checks."""
    cfg = config or RiskConfig()
    reasons: list[str] = []
    warnings: list[str] = []

    live_price = float(current_price) if is_num(current_price) and float(current_price) > 0 else entry_price
    # Risk check follows day-trader-skill rule: never understate risk if price ran above planned entry
    effective_entry = max(float(entry_price), live_price)
    price_ran_up = live_price > float(entry_price)

    if stop_loss >= effective_entry:
        reasons.append("Stop Loss berada di atas atau sama dengan harga acuan beli.")
    if effective_entry >= target_price:
        reasons.append("Harga pasar saat ini sudah menyentuh atau melewati Target Profit.")

    raw_risk = max(effective_entry - stop_loss, 0.0)
    raw_reward = max(target_price - effective_entry, 0.0)
    live_rr = round(raw_reward / raw_risk, 2) if raw_risk > 0 else 0.0

    if raw_risk > 0 and (raw_risk / effective_entry * 100) < 0.8:
        warnings.append("Jarak Stop Loss sangat rapat (<0.8% dari entry); rawan terkena noise fraksi BEI.")
    if price_ran_up and effective_entry < target_price:
        warnings.append(
            f"Harga terkini (Rp {live_price:,.0f}) sudah di atas batas entry rencana (Rp {entry_price:,.0f}); "
            f"risiko dihitung konservatif dari harga terkini."
        )

    if live_rr < cfg.min_reward_risk and effective_entry < target_price and stop_loss < effective_entry:
        reasons.append(f"Risk/Reward aktual ({live_rr:.2f}x) di bawah batas minimum ({cfg.min_reward_risk:.1f}x).")

    fee_per_share = (effective_entry * cfg.buy_fee_pct / 100.0) + (stop_loss * cfg.sell_fee_pct / 100.0)
    net_risk_per_share = raw_risk + fee_per_share
    cost_per_lot = effective_entry * (1.0 + cfg.buy_fee_pct / 100.0) * 100.0

    max_risk_idr = cfg.budget_idr * (cfg.max_risk_pct / 100.0)
    max_pos_idr = cfg.budget_idr * (cfg.max_position_pct / 100.0)
    investable_cash_idr = cfg.budget_idr * (1.0 - cfg.cash_buffer_pct / 100.0)

    lots_by_risk = int(max_risk_idr // (net_risk_per_share * 100.0)) if net_risk_per_share > 0 else 0
    lots_by_pos = int(max_pos_idr // cost_per_lot) if cost_per_lot > 0 else 0
    lots_by_cash = int(investable_cash_idr // cost_per_lot) if cost_per_lot > 0 else 0

    candidates = [
        ("batas risiko maks", lots_by_risk),
        (f"batas porsi {cfg.max_position_pct:.0f}%", lots_by_pos),
        ("sisa kas tersedia", lots_by_cash),
    ]
    limiting_factor, lots = min(candidates, key=lambda x: x[1])
    lots = max(0, lots)

    if lots < 1 and not reasons:
        reasons.append(
            f"1 Lot minimal membutuhkan risiko ~Rp {net_risk_per_share * 100:,.0f}, "
            f"melebihi batas rugi Rp {max_risk_idr:,.0f} ({cfg.max_risk_pct:.1f}% modal)."
        )

    order_value_idr = round(lots * 100.0 * effective_entry, 0)
    max_loss_idr = round(lots * 100.0 * net_risk_per_share, 0)
    max_gain_idr = round(lots * 100.0 * max(0.0, raw_reward - (effective_entry * cfg.buy_fee_pct + target_price * cfg.sell_fee_pct) / 100.0), 0)

    verdict = "PASS" if not reasons and lots >= 1 else "BLOCK"

    return {
        "verdict": verdict,
        "reasons": reasons,
        "warnings": warnings,
        "budget_idr": cfg.budget_idr,
        "is_custom_budget": cfg.is_custom_budget,
        "max_risk_pct": cfg.max_risk_pct,
        "max_risk_idr": max_risk_idr,
        "effective_entry": effective_entry,
        "live_rr": live_rr,
        "lots": lots,
        "shares": lots * 100,
        "order_value_idr": order_value_idr,
        "max_loss_idr": max_loss_idr,
        "max_gain_idr": max_gain_idr,
        "limiting_factor": limiting_factor,
        "lots_by_risk": lots_by_risk,
        "lots_by_pos": lots_by_pos,
        "lots_by_cash": lots_by_cash,
    }


# --------------------------------------------------------------------------- #
# IDX Swing Time Machine (Monte Carlo + Historical Setup Replay)
# --------------------------------------------------------------------------- #
def build_daily_ratio_pool(df: pd.DataFrame) -> list[tuple[float, float, float, float]]:
    """Build daily relative bar pool (O, H, L, C) / prev_close, filtering halts and split spikes."""
    if df is None or df.empty:
        return []
    req_cols = {"Open", "High", "Low", "Close"}
    if not req_cols.issubset(df.columns):
        return []

    clean = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if "Volume" in clean.columns and (clean["Volume"] > 0).any():
        clean = clean[clean["Volume"] > 0]
    if len(clean) < 10:
        return []

    opens = clean["Open"].astype(float).tolist()
    highs = clean["High"].astype(float).tolist()
    lows = clean["Low"].astype(float).tolist()
    closes = clean["Close"].astype(float).tolist()

    pool: list[tuple[float, float, float, float]] = []
    for i in range(1, len(closes)):
        pc = closes[i - 1]
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        if pc <= 0 or min(o, h, l, c) <= 0:
            continue
        if h < l:
            continue
        r_c = c / pc
        # Filter extreme corporate action / unadjusted split spikes outside BEI auto-rejection bounds
        if not (0.55 <= r_c <= 1.65):
            continue
        pool.append((o / pc, h / pc, l / pc, r_c))
    return pool


def _pct_quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals))))
    return float(sorted_vals[idx])


def time_machine_verdict(p_target: float, p_stop: float, p_neither: float,
                         r_target: float, avg_r: float) -> tuple[str, list[str]]:
    """Compare resolved target share against theoretical break-even winrate 1/(1+R)."""
    notes: list[str] = []
    resolved = p_target + p_stop
    if resolved <= 0:
        return (
            "Tidak ada simulasi yang menyentuh Target maupun Stop dalam horizon waktu ini.",
            notes,
        )

    share = p_target / resolved
    break_even = 1.0 / (1.0 + max(0.01, r_target))
    diff = share - break_even

    if abs(diff) < 0.05:
        label = "Peluang Seimbang / Mendekati Coin Flip" if abs(r_target - 1.0) < 0.1 else "Mendekati Titik Impas (Break-Even)"
        verdict = f"{label} (Target duluan {p_target*100:.1f}% vs Stop duluan {p_stop*100:.1f}%; winrate {share*100:.1f}% vs impas {break_even*100:.1f}%)."
    elif diff >= 0.15:
        verdict = f"Kuat Mengarah ke Target (+{diff*100:.1f} poin di atas impas {break_even*100:.1f}%)."
    elif diff >= 0.05:
        verdict = f"Cenderung ke Target (+{diff*100:.1f} poin di atas impas {break_even*100:.1f}%)."
    elif diff <= -0.15:
        verdict = f"Kuat Mengarah ke Stop Loss ({diff*100:.1f} poin di bawah impas {break_even*100:.1f}%)."
    else:
        verdict = f"Cenderung ke Stop Loss ({diff*100:.1f} poin di bawah impas {break_even*100:.1f}%)."

    if p_neither > 0.40:
        notes.append(f"{p_neither*100:.1f}% simulasi masih terbuka pada akhir horizon (ditentukan harga penutupan).")
    if diff > 0 and avg_r < 0:
        notes.append(f"Catatan: Rata-rata R negatif ({avg_r:+.3f}R) karena jalur yang belum menyentuh target/stop berakhir lebih rendah.")
    elif diff < 0 and avg_r > 0:
        notes.append(f"Catatan: Rata-rata R tetap positif ({avg_r:+.3f}R) terbantu skenario yang bertahan naik hingga akhir horizon.")

    return verdict, notes


def run_swing_time_machine(df: pd.DataFrame, entry: float, stop: float, target: float,
                           horizon_days: int = DEFAULT_HORIZON_DAYS,
                           replays: int = DEFAULT_REPLAYS,
                           seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run seeded Monte Carlo bootstrap over historical daily bars using conservative stop-first rules."""
    if not (stop < entry < target):
        return {"available": False, "reason": "Level rencana harus memenuhi Stop < Entry < Target."}

    pool = build_daily_ratio_pool(df)
    if len(pool) < 40:
        return {"available": False, "reason": f"Data historis bersih kurang ({len(pool)} hari; butuh >= 40 hari)."}

    risk = entry - stop
    r_target = round((target - entry) / risk, 4)

    rng = random.Random(seed)
    choice = rng.choice
    n_pool = len(pool)

    cnt_target = 0
    cnt_stop = 0
    cnt_neither = 0
    cnt_green = 0
    final_closes: list[float] = []
    r_outcomes: list[float] = []

    for _ in range(replays):
        p = float(entry)
        outcome = "neither"
        for _day in range(horizon_days):
            _, h, l, c = choice(pool)
            hi = p * h
            lo = p * l
            cl = p * c
            # Conservative call: if both stop and target hit in the same daily bar, count as stop
            if lo <= stop:
                outcome = "stop"
                p = cl
                break
            if hi >= target:
                outcome = "target"
                p = cl
                break
            p = cl

        final_closes.append(p)
        if outcome == "target":
            cnt_target += 1
            cnt_green += 1
            r_outcomes.append(r_target)
        elif outcome == "stop":
            cnt_stop += 1
            r_outcomes.append(-1.0)
        else:
            cnt_neither += 1
            if p > entry:
                cnt_green += 1
            r_outcomes.append((p - entry) / risk)

    sorted_closes = sorted(final_closes)
    p_target = cnt_target / replays
    p_stop = cnt_stop / replays
    p_neither = cnt_neither / replays
    p_green = cnt_green / replays
    avg_r = round(sum(r_outcomes) / replays, 3)

    verdict, notes = time_machine_verdict(p_target, p_stop, p_neither, r_target, avg_r)

    return {
        "available": True,
        "pool_days": n_pool,
        "horizon_days": horizon_days,
        "replays": replays,
        "seed": seed,
        "r_target": round(r_target, 2),
        "p_target": round(p_target, 4),
        "p_stop": round(p_stop, 4),
        "p_neither": round(p_neither, 4),
        "p_green": round(p_green, 4),
        "avg_r": avg_r,
        "p5_close": round(_pct_quantile(sorted_closes, 0.05), 0),
        "median_close": round(_pct_quantile(sorted_closes, 0.50), 0),
        "p95_close": round(_pct_quantile(sorted_closes, 0.95), 0),
        "verdict": verdict,
        "notes": notes,
    }


def replay_historical_setup(df: pd.DataFrame, target_r: float = 1.5,
                            stop_atr_mult: float = 1.5,
                            horizon_days: int = DEFAULT_HORIZON_DAYS) -> dict[str, Any]:
    """Backtest Breakout-20D & Reclaim-SMA20 setups across actual past bars (non-overlapping)."""
    if df is None or len(df) < 40 or not {"High", "Low", "Close"}.issubset(df.columns):
        return {"available": False, "reason": "Data historis tidak mencukupi untuk backtest aturan."}

    clean = df.dropna(subset=["High", "Low", "Close"]).copy()
    if "Volume" in clean.columns and (clean["Volume"] > 0).any():
        clean = clean[clean["Volume"] > 0]
    if len(clean) < 40:
        return {"available": False, "reason": "Bar historis valid kurang dari 40 sesi."}

    highs = clean["High"].astype(float).tolist()
    lows = clean["Low"].astype(float).tolist()
    closes = clean["Close"].astype(float).tolist()

    # Simple 14-day True Range ATR series
    trs = [highs[0] - lows[0]]
    for i in range(1, len(closes)):
        tr = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
        trs.append(tr)

    results: dict[str, dict[str, Any]] = {}
    for setup_name in ("breakout_20d", "reclaim_ma20"):
        trades: list[dict[str, Any]] = []
        skip_until = -1
        for i in range(21, len(closes) - horizon_days):
            if i <= skip_until:
                continue

            triggered = False
            if setup_name == "breakout_20d":
                hi20 = max(closes[i - 20:i])
                triggered = closes[i] > hi20
            else:
                ma20_prev = sum(closes[i - 20:i]) / 20.0
                ma20_curr = sum(closes[i - 19:i + 1]) / 20.0
                triggered = closes[i - 1] < ma20_prev and closes[i] > ma20_curr

            if not triggered:
                continue

            atr14 = sum(trs[i - 13:i + 1]) / 14.0
            entry = closes[i]
            stop = entry - max(atr14 * stop_atr_mult, entry * 0.02)
            risk = entry - stop
            if risk <= 0:
                continue
            target = entry + target_r * risk

            outcome = "open"
            exit_bar = i + horizon_days
            for j in range(i + 1, i + horizon_days + 1):
                if lows[j] <= stop:
                    outcome = "stop"
                    exit_bar = j
                    break
                if highs[j] >= target:
                    outcome = "target"
                    exit_bar = j
                    break

            r_val = target_r if outcome == "target" else -1.0 if outcome == "stop" else (closes[i + horizon_days] - entry) / risk
            trades.append({"outcome": outcome, "r": r_val})
            skip_until = exit_bar  # non-overlapping check

        t_cnt = sum(1 for t in trades if t["outcome"] == "target")
        s_cnt = sum(1 for t in trades if t["outcome"] == "stop")
        o_cnt = sum(1 for t in trades if t["outcome"] == "open")
        avg_r = round(sum(t["r"] for t in trades) / len(trades), 3) if trades else 0.0
        results[setup_name] = {
            "triggered": len(trades),
            "target": t_cnt,
            "stop": s_cnt,
            "neither": o_cnt,
            "avg_r": avg_r,
        }

    return {
        "available": True,
        "sessions_checked": len(closes),
        "setups": results,
    }


# --------------------------------------------------------------------------- #
# Indonesian Capital Market News Tagger
# --------------------------------------------------------------------------- #
_NEWS_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("UMA/SUSPENSI", re.compile(r"\b(?:suspensi|suspend|uma|unusual market|penghentian sementara|gembok)\b", re.I)),
    ("DIVIDEN", re.compile(r"\b(?:dividen|cum date|ex date|payout)\b", re.I)),
    ("BUYBACK", re.compile(r"\b(?:buyback|pembelian kembali saham)\b", re.I)),
    ("RIGHT_ISSUE", re.compile(r"\b(?:right issue|hmetd|private placement|penambahan modal)\b", re.I)),
    ("LABA", re.compile(r"\b(?:laba bersih|laba usaha|pendapatan|kuartal|q[1-4]\b|rugi bersih|kinerja)\b", re.I)),
    ("AKUISISI", re.compile(r"\b(?:akuisisi|merger|takeover|caplok|divestasi|kontrak baru)\b", re.I)),
    ("MAKRO/BI", re.compile(r"\b(?:bi rate|suku bunga|the fed|fomc|inflasi|rupiah|ihsg|danantara|apbn|tarif)\b", re.I)),
    ("KOMODITAS", re.compile(r"\b(?:emas|gold|nikel|batu bara|batubara|minyak|crude|wti|cpo|tembaga)\b", re.I)),
    ("RATING", re.compile(r"\b(?:target harga|rekomendasi|overweight|underweight|upgrade|downgrade)\b", re.I)),
]


def tag_news_headline(title: str) -> list[str]:
    """Return BEI-specific catalyst tags matching an Indonesian headline."""
    tags = [tag for tag, rx in _NEWS_RULES if rx.search(title or "")]
    return tags[:3]


# --------------------------------------------------------------------------- #
# Shared Telegram Chunking & Delivery
# --------------------------------------------------------------------------- #
def strip_markdown(text: str) -> str:
    text = re.sub(r"\\([_*`\[])", r"\1", text)
    return re.sub(r"[*`]", "", text)


def split_message(text: str, limit: int = TELEGRAM_MAX_LEN) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        if len(current) + len(line) > limit and current:
            chunks.append(current.rstrip())
            current = ""
        while len(line) > limit:
            chunks.append(line[:limit])
            line = line[limit:]
        current += line
    if current.strip():
        chunks.append(current.rstrip())
    return chunks


def build_dashboard_url(base_url: str | None, ticker: str | None = None) -> str | None:
    """Return a clean dashboard deep-link URL when base_url is configured, else None."""
    raw = (base_url or "").strip()
    if not raw:
        return None
    parsed = urlsplit(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    clean_ticker = (ticker or "").strip().upper().removesuffix(".JK")
    if not clean_ticker:
        return raw
    params = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k != "ticker"]
    params.append(("ticker", clean_ticker))
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(params), parsed.fragment))


def build_dashboard_reply_markup(base_url: str | None, ticker: str | None = None) -> dict[str, Any] | None:
    """Build Telegram inline_keyboard URL button pointing to the dashboard, or None if unset."""
    url = build_dashboard_url(base_url, ticker=ticker)
    if not url:
        return None
    return {"inline_keyboard": [[{"text": "Open full analysis", "url": url}]]}


def _send_chunk(
    text: str,
    token: str,
    chat_id: str,
    attempts: int = 4,
    reply_markup: dict[str, Any] | None = None,
) -> None:
    import requests

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload: dict[str, Any] = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True,
    }
    if reply_markup:
        payload["reply_markup"] = reply_markup
    for attempt in range(1, attempts + 1):
        try:
            resp = requests.post(url, json=payload, timeout=HTTP_TIMEOUT)
        except requests.RequestException as exc:
            log.warning("Telegram network error (attempt %d): %s",
                        attempt, str(exc).replace(token, "***"))
            time.sleep(2 ** attempt)
            continue

        if resp.ok:
            return

        try:
            body = resp.json()
        except ValueError:
            body = {}
        description = str(body.get("description", resp.text[:200]))

        if resp.status_code == 429:
            wait = int(body.get("parameters", {}).get("retry_after", 5))
            log.warning("Telegram rate limited; retrying in %ss", wait)
            time.sleep(wait)
            continue
        if resp.status_code == 400 and "parse" in description.lower() and "parse_mode" in payload:
            log.warning("Telegram rejected Markdown (%s); resending as plain text.", description)
            payload = {
                "chat_id": chat_id,
                "text": strip_markdown(text),
                "disable_web_page_preview": True,
            }
            if reply_markup:
                payload["reply_markup"] = reply_markup
            continue
        if resp.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        raise RuntimeError(f"Telegram API error {resp.status_code}: {description}")
    raise RuntimeError("Telegram delivery failed after retries")


def send_telegram(
    text: str,
    token: str,
    chat_id: str,
    reply_markup: dict[str, Any] | None = None,
) -> None:
    chunks = split_message(text)
    last_idx = len(chunks) - 1
    for idx, chunk in enumerate(chunks):
        chunk_markup = reply_markup if (reply_markup and idx == last_idx) else None
        _send_chunk(chunk, token, chat_id, reply_markup=chunk_markup)
    log.info("Message delivered to Telegram.")
