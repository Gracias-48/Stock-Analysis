#!/usr/bin/env python3
"""
idx_scanner.py - Quantified IDX Liquid Stock Setup Scanner (LQ45 / IDX80 Universe).

Adapted from Jakeschincariol/day-trader-skill `trader-scanner/scan.py` for BEI:
Scans liquid IDX equities on completed daily bars using rule-based criteria:
  - breakout_20d    : Close breaks above the highest close of the previous 20 sessions
  - bull_flag       : >10% gain in prior 10 sessions followed by <5% tight 5-day consolidation
  - reclaim_ma20    : Prior close below SMA(20), latest close back above SMA(20)
  - oversold_bounce : Yesterday RSI(14) < 30 and today closed green
  - oversold        : RSI(14) < 30

All hits are filtered by minimum price (Rp 100) and 20-day average turnover
(>= Rp 5 Miliar/day), then sorted by daily turnover descending so illiquid names
cannot crowd out institutional setups.

Usage:
  python idx_scanner.py                # print scan summary
  python idx_scanner.py --telegram     # send formatted scan report to Telegram
  python idx_scanner.py --json         # output JSON
  python idx_scanner.py --dry-run      # force stdout report
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import yfinance as yf

from export_state import export_scanner_state
from idx_quant import build_dashboard_reply_markup, is_num, send_telegram
from strategies import get_registered_strategies

WIB = timezone(timedelta(hours=7), name="WIB")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("idx_scanner")

# Curated ~80-stock IDX liquid universe (LQ45 / IDX80 / Sector Leaders)
IDX80_UNIVERSE: dict[str, str] = {
    # Perbankan & Keuangan
    "BBCA": "Perbankan", "BBRI": "Perbankan", "BMRI": "Perbankan", "BBNI": "Perbankan",
    "BRIS": "Perbankan", "BBTN": "Perbankan", "BNGA": "Perbankan", "NISP": "Perbankan",
    "BDMN": "Perbankan", "ARTO": "Perbankan", "PNBN": "Perbankan", "SRTG": "Investasi",
    # Energi, Batubara & Migas
    "ADRO": "Energi", "AADI": "Energi", "PTBA": "Energi", "ITMG": "Energi",
    "INDY": "Energi", "HRUM": "Energi", "MEDC": "Migas", "AKRA": "Energi",
    "PGAS": "Gas & Infra", "PGEO": "Energi", "BREN": "Energi", "CUAN": "Energi",
    "RAJA": "Migas", "ELSA": "Migas", "BUMI": "Energi", "DEWA": "Energi",
    "DSSA": "Energi", "TOBA": "Energi", "ENRG": "Migas",
    # Tambang, Mineral & Material
    "ANTM": "Tambang", "MDKA": "Tambang", "INCO": "Tambang", "AMMN": "Tambang",
    "MBMA": "Tambang", "NCKL": "Tambang", "TINS": "Tambang", "BRMS": "Tambang",
    "PSAB": "Tambang", "UNTR": "Alat Berat", "TPIA": "Petrokimia", "BRPT": "Petrokimia",
    "ESSA": "Petrokimia", "INKP": "Pulp & Kertas", "TKIM": "Pulp & Kertas",
    # Telekomunikasi & Infrastruktur
    "TLKM": "Telco", "ISAT": "Telco", "EXCL": "Telco", "MTEL": "Menara",
    "TOWR": "Menara", "TBIG": "Menara", "JSMR": "Infrastruktur",
    # Konsumer, Kesehatan & Ritel
    "ICBP": "Konsumer", "INDF": "Konsumer", "MYOR": "Konsumer", "UNVR": "Konsumer",
    "KLBF": "Kesehatan", "SIDO": "Kesehatan", "MIKA": "Kesehatan", "HEAL": "Kesehatan",
    "SILO": "Kesehatan", "AMRT": "Ritel", "ACES": "Ritel", "MAPI": "Ritel",
    "MAPA": "Ritel", "ERAA": "Ritel", "CPIN": "Poultry", "JPFA": "Poultry",
    # Konglomerasi, Industri, Semen & Properti
    "ASII": "Otomotif", "SMGR": "Semen", "INTP": "Semen", "CTRA": "Properti",
    "BSDE": "Properti", "PWON": "Properti", "SMRA": "Properti", "PANI": "Properti",
    # Teknologi & Media
    "GOTO": "Teknologi", "BUKA": "Teknologi", "EMTK": "Media & Tech", "SCMA": "Media",
}

LQ45_SUBSET: list[str] = [
    "BBCA", "BBRI", "BMRI", "BBNI", "BRIS", "BBTN", "ARTO", "ADRO", "PTBA",
    "ITMG", "MEDC", "AKRA", "PGAS", "PGEO", "BREN", "ANTM", "MDKA", "INCO",
    "AMMN", "MBMA", "UNTR", "TLKM", "ISAT", "EXCL", "MTEL", "TOWR", "JSMR",
    "ICBP", "INDF", "UNVR", "KLBF", "SIDO", "AMRT", "ACES", "MAPI", "CPIN",
    "JPFA", "ASII", "INKP", "SMGR", "INTP", "CTRA", "BSDE", "PWON", "GOTO",
]

SETUP_LABELS: dict[str, tuple[str, str]] = {
    "breakout_20d": ("🚀", "Breakout 20D (Strategy)"),
    "pullback_uptrend": ("🎯", "Pullback in Uptrend (Strategy)"),
    "bull_flag": ("🚩", "Bull Flag Consolidation"),
    "reclaim_ma20": ("📈", "Reclaim SMA(20)"),
    "oversold_bounce": ("🔄", "Oversold Bounce (RSI < 30 → Hijau)"),
    "oversold": ("📉", "Oversold (RSI < 30)"),
}


def rsi_wilder(closes: list[float], length: int = 14) -> float | None:
    """Compute Wilder's RSI(14) cleanly without external TA side-effects."""
    if len(closes) < length + 1:
        return None
    gains = [max(0.0, closes[i] - closes[i - 1]) for i in range(1, len(closes))]
    losses = [max(0.0, closes[i - 1] - closes[i]) for i in range(1, len(closes))]
    avg_gain = sum(gains[:length]) / length
    avg_loss = sum(losses[:length]) / length
    for i in range(length, len(gains)):
        avg_gain = (avg_gain * (length - 1) + gains[i]) / length
        avg_loss = (avg_loss * (length - 1) + losses[i]) / length
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def find_setups(closes: list[float]) -> tuple[list[str], dict[str, Any]]:
    """Evaluate 5 deterministic daily setup rules on completed daily closes (oldest first)."""
    if len(closes) < 30:
        return [], {}

    last = float(closes[-1])
    prev = float(closes[-2])
    if last <= 0 or prev <= 0:
        return [], {}

    hi20 = max(closes[-21:-1])
    ma20 = sum(closes[-20:]) / 20.0
    ma20_prev = sum(closes[-21:-1]) / 20.0

    base_16 = float(closes[-16])
    run_10d = (float(closes[-6]) / base_16 - 1.0) if base_16 > 0 else 0.0
    rng5 = (max(closes[-5:]) - min(closes[-5:])) / last

    r_curr = rsi_wilder(closes)
    r_prev = rsi_wilder(closes[:-1])

    tags: list[str] = []
    if last > hi20:
        tags.append("breakout_20d")
    if run_10d > 0.10 and rng5 < 0.05:
        tags.append("bull_flag")
    if prev < ma20_prev and last > ma20:
        tags.append("reclaim_ma20")
    if r_curr is not None and r_curr < 30.0:
        tags.append("oversold")
    if r_prev is not None and r_prev < 30.0 and last > prev:
        tags.append("oversold_bounce")

    change_pct = (last - prev) / prev * 100.0
    metrics = {
        "close": last,
        "prev_close": prev,
        "change_pct": round(change_pct, 2),
        "rsi": r_curr,
        "ma20": round(ma20, 2),
        "high20": round(hi20, 2),
        "run_pct": round(run_10d * 100.0, 2),
        "range5_pct": round(rng5 * 100.0, 2),
    }
    return tags, metrics


def _extract_ticker_df(raw_df: pd.DataFrame, symbol_jk: str, single_ticker: bool) -> pd.DataFrame | None:
    if raw_df is None or raw_df.empty:
        return None
    if single_ticker:
        return raw_df
    if isinstance(raw_df.columns, pd.MultiIndex):
        lvl0 = raw_df.columns.get_level_values(0)
        if symbol_jk in lvl0:
            return raw_df[symbol_jk]
        lvl1 = raw_df.columns.get_level_values(1)
        if symbol_jk in lvl1:
            return raw_df.xs(symbol_jk, axis=1, level=1)
        return None
    return raw_df


def scan_frames(
    ticker_frames: dict[str, pd.DataFrame],
    sector_map: dict[str, str] | None = None,
    min_price: float = 100.0,
    min_turnover_idr: float = 5_000_000_000.0,
) -> dict[str, Any]:
    """Pure, offline-testable scanner over {TICKER: DataFrame(Close, Volume)}."""
    sectors = sector_map or IDX80_UNIVERSE
    requested = len(ticker_frames)
    usable = 0
    illiquid = 0
    failed = 0
    hits: list[dict[str, Any]] = []
    quotes: dict[str, dict[str, Any]] = {}
    latest_date: str | None = None

    for ticker, df in ticker_frames.items():
        if df is None or df.empty or "Close" not in df.columns:
            failed += 1
            continue

        clean = df.dropna(subset=["Close"]).copy()
        if "Volume" in clean.columns and (clean["Volume"] > 0).any():
            clean = clean[clean["Volume"] > 0]

        if len(clean) < 30:
            failed += 1
            continue

        usable += 1
        closes = [float(x) for x in clean["Close"].tolist()]
        volumes = [float(x) for x in clean["Volume"].tolist()] if "Volume" in clean.columns else [0.0] * len(closes)

        last_close = closes[-1]
        last_vol = volumes[-1]
        last_turnover = last_close * last_vol

        avg_vol_20 = sum(volumes[-20:]) / 20.0
        avg_turnover_20 = sum(c * v for c, v in zip(closes[-20:], volumes[-20:])) / 20.0
        vol_ratio = round(last_vol / avg_vol_20, 2) if avg_vol_20 > 0 else None

        idx_last = clean.index[-1]
        bar_date = idx_last.strftime("%Y-%m-%d") if hasattr(idx_last, "strftime") else str(idx_last)[:10]

        tags, metrics = find_setups(closes)
        strategy_signals: list[dict[str, Any]] = []
        has_ohlc = {"Open", "High", "Low", "Close"}.issubset(clean.columns)
        if has_ohlc:
            for strat in get_registered_strategies():
                sig = strat.evaluate(clean)
                if sig is not None:
                    strategy_signals.append(sig.to_dict())

            if len(clean) >= 200:
                # Drive strategy tags exclusively from strategy modules when 200+ OHLCV bars exist
                tags = [t for t in tags if t not in {"breakout_20d", "pullback_uptrend"}]
                for s_sig in strategy_signals:
                    s_name = str(s_sig.get("strategy") or "")
                    if s_name and s_name not in tags:
                        tags.insert(0, s_name)
            else:
                for s_sig in strategy_signals:
                    s_name = str(s_sig.get("strategy") or "")
                    if s_name and s_name not in tags:
                        tags.append(s_name)

        primary_sig = max(strategy_signals, key=lambda s: float(s.get("risk_reward_ratio") or 0.0)) if strategy_signals else None

        quotes[ticker] = {
            "close": last_close,
            "change_pct": metrics.get("change_pct"),
            "rsi": metrics.get("rsi"),
            "ma20": metrics.get("ma20"),
            "vol_ratio_20d": vol_ratio,
            "turnover_b": round(last_turnover / 1e9, 2),
            "bar_date": bar_date,
            "sector": sectors.get(ticker, "Lainnya"),
        }

        if last_close < min_price or avg_turnover_20 < min_turnover_idr:
            illiquid += 1
            continue

        if latest_date is None or bar_date > latest_date:
            latest_date = bar_date

        if tags:
            hit_obj: dict[str, Any] = {
                "ticker": ticker,
                "sector": sectors.get(ticker, "Lainnya"),
                "bar_date": bar_date,
                "setups": tags,
                "turnover_idr": last_turnover,
                "turnover_b": round(last_turnover / 1e9, 2),
                "vol_ratio_20d": vol_ratio,
                **metrics,
            }
            if primary_sig:
                hit_obj.update({
                    "strategy": primary_sig.get("strategy"),
                    "strategy_display": primary_sig.get("display_name"),
                    "entry_low": primary_sig.get("entry_low"),
                    "entry_high": primary_sig.get("entry_high"),
                    "entry_range": primary_sig.get("entry_range"),
                    "stop_loss": primary_sig.get("stop_loss"),
                    "target_price": primary_sig.get("target_price"),
                    "risk_reward_ratio": primary_sig.get("risk_reward_ratio"),
                    "rationale": list(primary_sig.get("rationale") or []),
                    "invalidation": primary_sig.get("invalidation"),
                    "max_holding_days": primary_sig.get("max_holding_days"),
                    "strategy_signals": strategy_signals,
                })
            hits.append(hit_obj)

    hits.sort(key=lambda h: h["turnover_idr"], reverse=True)
    grouped: dict[str, list[dict[str, Any]]] = {k: [] for k in SETUP_LABELS}
    for hit in hits:
        for s in hit["setups"]:
            if s in grouped:
                grouped[s].append(hit)

    return {
        "as_of": latest_date or datetime.now(WIB).strftime("%Y-%m-%d"),
        "requested": requested,
        "usable": usable,
        "failed": failed,
        "illiquid": illiquid,
        "hit_count": len(hits),
        "hits": hits,
        "by_setup": grouped,
        "quotes": quotes,
    }


def resolve_universe_tickers(universe: str = "idx80", symbols: list[str] | None = None) -> list[str]:
    """Resolve list of IDX tickers (without .JK suffix) from universe name or custom symbols."""
    if symbols:
        return [s.strip().upper().removesuffix(".JK") for s in symbols if s.strip()]
    if universe.lower() == "lq45":
        return list(LQ45_SUBSET)
    return list(IDX80_UNIVERSE.keys())


def download_idx_frames(tickers: list[str], period: str = "3mo") -> dict[str, pd.DataFrame]:
    """Download daily OHLCV DataFrames via batch yf.download using shared scanner logic."""
    clean_tickers = [t.strip().upper().removesuffix(".JK") for t in tickers if t.strip()]
    if not clean_tickers:
        return {}

    tickers_jk = [f"{t}.JK" for t in clean_tickers]
    raw_df = yf.download(
        tickers_jk,
        period=period,
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        threads=True,
        progress=False,
    )

    single = len(tickers_jk) == 1
    frames: dict[str, pd.DataFrame] = {}
    for ticker, sym_jk in zip(clean_tickers, tickers_jk):
        sub = _extract_ticker_df(raw_df, sym_jk, single)
        frames[ticker] = sub if (sub is not None and not sub.empty) else pd.DataFrame()
    return frames


def scan_idx_market(
    universe: str = "idx80",
    symbols: list[str] | None = None,
    min_price: float = 100.0,
    min_turnover_idr: float = 5_000_000_000.0,
    period: str = "2y",
) -> dict[str, Any]:
    """Fetch 2y daily data via batch yf.download and run rule-based IDX scanner."""
    target_tickers = resolve_universe_tickers(universe=universe, symbols=symbols)
    log.info("Scanning %d IDX stocks (%s)...", len(target_tickers), universe.upper())
    frames = download_idx_frames(target_tickers, period=period)

    result = scan_frames(
        frames,
        sector_map=IDX80_UNIVERSE,
        min_price=min_price,
        min_turnover_idr=min_turnover_idr,
    )
    result["universe"] = universe.upper() if not symbols else "CUSTOM"
    return result


def format_scanner_telegram(scan_result: dict[str, Any], max_per_setup: int = 5) -> str:
    """Format IDX scanner output cleanly for Telegram legacy Markdown."""
    as_of = scan_result.get("as_of", "-")
    uni = scan_result.get("universe", "IDX80")
    usable = scan_result.get("usable", 0)
    requested = scan_result.get("requested", 0)
    failed = scan_result.get("failed", 0)
    illiquid = scan_result.get("illiquid", 0)
    hit_count = scan_result.get("hit_count", 0)

    lines = [
        f"📡 *IDX MARKET SCANNER ({uni}) — {as_of}*",
        f"Cakupan: {usable}/{requested} emiten terambil (gagal: {failed}, likuiditas <Rp 5M: {illiquid}) | Total hit: *{hit_count} saham*",
        "",
    ]

    if hit_count == 0:
        lines.append("• Belum ada saham likuid yang memenuhi rule teknikal pada penutupan terakhir.")
    else:
        by_setup = scan_result.get("by_setup", {})
        for key, (emoji, title) in SETUP_LABELS.items():
            items = by_setup.get(key, [])
            if not items:
                continue
            lines.append(f"{emoji} *{title}* ({len(items)}):")
            for h in items[:max_per_setup]:
                vol_str = f"Vol {h['vol_ratio_20d']:.1f}x" if is_num(h.get("vol_ratio_20d")) else ""
                rsi_str = f"RSI {h['rsi']:.0f}" if is_num(h.get("rsi")) else ""
                turn_str = f"Nilai Rp {h['turnover_b']:.1f}M"
                meta = " | ".join(p for p in (vol_str, rsi_str, turn_str) if p)
                lines.append(
                    f"• *{h['ticker']}* [{h['sector']}] Rp {h['close']:,.0f} ({h['change_pct']:+.2f}%) — {meta}"
                )
                strat_hit = None
                for cand in (h.get("strategy_signals") or []):
                    if cand.get("strategy") == key:
                        strat_hit = cand
                        break
                if strat_hit is None and h.get("entry_range") and h.get("stop_loss") and h.get("target_price"):
                    strat_hit = h
                if strat_hit and strat_hit.get("entry_range"):
                    rr_s = strat_hit.get("risk_reward_ratio")
                    rr_txt = f" (R:R 1:{float(rr_s):.2f})" if is_num(rr_s) else ""
                    s_disp = strat_hit.get("display_name") or strat_hit.get("strategy_display") or title
                    lines.append(
                        f"  ↳ _{s_disp}:_ Entry {strat_hit['entry_range']} | "
                        f"SL Rp {float(strat_hit['stop_loss']):,.0f} | TP Rp {float(strat_hit['target_price']):,.0f}{rr_txt}"
                    )
            if len(items) > max_per_setup:
                lines.append(f"  _+{len(items) - max_per_setup} emiten lain tersedia_")
            lines.append("")

    lines.append("💡 *Tip:* Daftar ini adalah filter aturan chart objektif (bukan sinyal beli otomatis). Ketik `/analyze <TICKER>` untuk uji Time Machine & Lot Sizing.")
    return "\n".join(lines).strip()


def format_scanner_prompt_block(scan_result: dict[str, Any], max_per_setup: int = 4) -> str:
    """Compact factual text summary of scanner results for injection into morning_brief prompt."""
    if not scan_result or not scan_result.get("hits"):
        return "- Tidak ada hit scanner teknikal pada penutupan terakhir."

    lines = [
        f"Cakupan Scan ({scan_result.get('universe', 'IDX80')}, per {scan_result.get('as_of')}): "
        f"{scan_result.get('usable', 0)}/{scan_result.get('requested', 0)} chart valid, {scan_result.get('hit_count', 0)} saham cocok aturan."
    ]
    by_setup = scan_result.get("by_setup", {})
    for key, (_emoji, title) in SETUP_LABELS.items():
        items = by_setup.get(key, [])
        if not items:
            continue
        snippets = []
        for h in items[:max_per_setup]:
            vol = f", Vol {h['vol_ratio_20d']:.1f}x" if is_num(h.get("vol_ratio_20d")) else ""
            lvl = ""
            if h.get("entry_range") and is_num(h.get("stop_loss")) and is_num(h.get("target_price")):
                lvl = f", Entry {h['entry_range']}, SL Rp {float(h['stop_loss']):,.0f}, TP Rp {float(h['target_price']):,.0f}"
            snippets.append(f"{h['ticker']} ({h['sector']}, Rp {h['close']:,.0f}, {h['change_pct']:+.2f}%{vol}{lvl})")
        lines.append(f"- {title}: " + "; ".join(snippets))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Quantified IDX Market Setup Scanner")
    parser.add_argument("--universe", default=os.getenv("SCAN_UNIVERSE", "idx80"), choices=["idx80", "lq45"])
    parser.add_argument("--symbols", default="", help="Comma-separated custom tickers (without .JK)")
    parser.add_argument("--min-price", type=float, default=100.0)
    parser.add_argument("--min-turnover", type=float, default=5_000_000_000.0)
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    parser.add_argument("--telegram", action="store_true", help="Deliver output to Telegram")
    parser.add_argument("--dry-run", action="store_true", help="Print output without sending to Telegram")
    args = parser.parse_args()

    custom_syms = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    result = scan_idx_market(
        universe=args.universe,
        symbols=custom_syms,
        min_price=args.min_price,
        min_turnover_idr=args.min_turnover,
    )

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    try:
        exported = export_scanner_state(result)
        log.info("Exported scanner JSON -> %s", exported["latest"])
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to export scanner JSON: %s", exc)

    msg = format_scanner_telegram(result)
    dry_run = args.dry_run or os.getenv("DRY_RUN", "").strip().lower() in {"1", "true", "yes"}
    send_tg = (args.telegram or os.getenv("SEND_TELEGRAM", "").strip().lower() in {"1", "true", "yes"}) and not dry_run

    if send_tg:
        bot_token = os.getenv("BOT_TOKEN", "").strip()
        chat_id = os.getenv("CHAT_ID", "").strip()
        if not (bot_token and chat_id):
            log.error("BOT_TOKEN and CHAT_ID must be set when sending to Telegram.")
            return 1
        top_hit = result["hits"][0]["ticker"] if result.get("hits") else None
        reply_markup = build_dashboard_reply_markup(os.getenv("DASHBOARD_URL"), ticker=top_hit)
        send_telegram(msg, bot_token, chat_id, reply_markup=reply_markup)
    else:
        print("\n" + "=" * 60 + "\n" + msg + "\n" + "=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
