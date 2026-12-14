#!/usr/bin/env python3
"""
deep_agent.py - LangGraph-orchestrated Multi-Agent Deep Stock Analyzer for IDX.
Inspired by TauricResearch/TradingAgents architecture.

Architecture & StateGraph:
--------------------------
1. 4 Parallel Domain Analysts:
   - Technical Analyst: Price Action, 1D/5D, SMA(20,50,200), EMA(10), RSI(14), MACD, ATR(14), 52W Range.
   - Fundamentals Analyst: P/E, Forward P/E, PBV (normalized for dual-currency), ROE, DER, Div Yield, Growth.
   - News Analyst: Ticker-specific Google News RSS + Macro IHSG context.
   - Volume & Flow Analyst: Volume anomaly ratio (vs 5D/20D MA), accumulation/distribution indication.
2. Researcher Debate:
   - Bull Researcher: Best conviction thesis (catalysts, undervaluation, technical setup).
   - Bear Researcher: Best counter-thesis (downside risks, value traps, resistance, debt).
3. Research Manager & Trader Proposal (Pydantic Structured Output):
   - Mediates debate into concrete trade plan: Entry range, TP, SL, Risk/Reward (reads watchlist.json if present).
4. Risk Management & Portfolio Manager Final Decision:
   - 5-Tier Rating Scale: BUY | OVERWEIGHT | HOLD | UNDERWEIGHT | SELL with horizon and allocation advice.
5. Telegram Executive Delivery:
   - Formatted for mobile Telegram reading with message chunking and delivery retry.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import math
import os
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, TypedDict

# pyrefly: ignore [missing-import]
import feedparser
import pandas as pd
import pandas_ta as ta
import requests
# pyrefly: ignore [missing-import]
import yfinance as yf
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from backtest.engine import load_latest_backtest_stats
from export_state import export_analysis_state
from idx_quant import (
    DEFAULT_HORIZON_DAYS,
    DEFAULT_REPLAYS,
    DEFAULT_SEED,
    build_dashboard_reply_markup,
    parse_budget_str,
    replay_historical_setup,
    resolve_risk_config,
    run_swing_time_machine,
    send_telegram,
    size_idx_position,
    split_message,
    tag_news_headline,
    validate_and_normalize_plan,
)
from strategies import get_registered_strategies

# --------------------------------------------------------------------------- #
# Configuration & Setup
# --------------------------------------------------------------------------- #
WIB = timezone(timedelta(hours=7), name="WIB")
BASE_DIR = Path(__file__).resolve().parent
WATCHLIST_PATH = BASE_DIR / "watchlist.json"

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip() or "gemini-4-hydrogen"
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "").strip() or "gemini-3.8-flash"
HTTP_TIMEOUT = 20
TELEGRAM_MAX_LEN = 4000
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("deep_agent")


# --------------------------------------------------------------------------- #
# Pydantic Schemas for Structured Output
# --------------------------------------------------------------------------- #
class TraderPlan(BaseModel):
    action: str = Field(description="Rekomendasi aksi (e.g. Akumulasi Beli, Buy on Weakness, Hold / Wait and See, Profit Taking, Sell / Stop Loss)")
    entry_range: str = Field(description="Rentang harga beli ideal (e.g. Rp 3.050 - Rp 3.120)")
    target_price: float = Field(description="Target harga jual / Take Profit (TP)")
    stop_loss: float = Field(description="Batas proteksi risiko / Stop Loss (SL)")
    risk_reward_ratio: float = Field(description="Rasio potensi keuntungan terhadap risiko (e.g. 2.5)")
    key_catalyst: str = Field(description="Katalis utama pendorong harga dalam 1-2 kalimat")
    primary_risk: str = Field(description="Risiko penurunan utama dalam 1-2 kalimat")


class TraderCommentary(BaseModel):
    """Gemini commentary-only schema: explains strategy setup and applies news/risk veto without inventing prices."""

    explanation: str = Field(description="Penjelasan singkat setup strategi dan konteks pasar (1-2 kalimat)")
    key_catalyst: str = Field(description="Katalis pendorong utama (1 kalimat)")
    primary_risk: str = Field(description="Risiko penurunan utama (1 kalimat)")
    veto: bool = Field(default=False, description="True jika berita (UMA/suspensi/right issue dilutif/rugi berat) membuat setup tidak aman")
    veto_reason: str = Field(default="", description="Alasan veto singkat jika veto=true, kosong jika false")


class PortfolioDecision(BaseModel):
    rating: str = Field(description="Rating 5-tier: BUY, OVERWEIGHT, HOLD, UNDERWEIGHT, SELL")
    time_horizon: str = Field(description="Horizon investasi (e.g. 1-4 minggu / Swing Trade, 1-3 bulan / Position Trade)")
    allocation_advice: str = Field(description="Saran porsi alokasi modal (e.g. 5-10% dari total portofolio)")
    strategic_summary: str = Field(description="Kesimpulan strategis ringkas dalam 2-3 kalimat tajam")


class PortfolioSummaryOnly(BaseModel):
    """Gemini summary-only output; rating is locked by deterministic rules."""

    strategic_summary: str = Field(description="Kesimpulan strategis ringkas dalam 2-3 kalimat tajam sesuai rating yang dikunci")


def normalize_ticker(raw: str) -> tuple[str, str]:
    cleaned = (raw or "").strip().upper()
    if cleaned.endswith(".JK"):
        cleaned = cleaned[:-3]
    return cleaned, f"{cleaned}.JK"


def split_ticker_and_budget(raw_ticker: str, raw_budget: str = "") -> tuple[str, str]:
    """Allow passing 'BBRI 50jt' via TARGET_TICKER or separate budget arg."""
    parts = (raw_ticker or "").strip().split()
    ticker_part = parts[0] if parts else "BBRI"
    budget_part = raw_budget.strip() or (" ".join(parts[1:]) if len(parts) > 1 else "")
    return ticker_part, budget_part


# --------------------------------------------------------------------------- #
# State Definition
# --------------------------------------------------------------------------- #
class AgentState(TypedDict, total=False):
    ticker: str
    symbol: str
    company_name: str
    sector: str
    as_of: str
    quote_freshness: str
    budget_input: str
    watchlist_entry: dict[str, Any] | None
    ohlcv_records: list[dict[str, Any]]
    technical: dict[str, Any]
    fundamentals: dict[str, Any]
    news: list[dict[str, Any]]
    unusual_move_note: str
    volume_flow: dict[str, Any]
    macro_context: dict[str, Any]
    bull_thesis: str
    bear_thesis: str
    strategy_signals: list[dict[str, Any]]
    selected_signal: dict[str, Any] | None
    strategy_backtest: dict[str, Any] | None
    trigger_hints: list[str]
    trader_plan: dict[str, Any]
    risk_check: dict[str, Any]
    time_machine: dict[str, Any]
    history_backtest: dict[str, Any]
    portfolio_decision: dict[str, Any]
    report_text: str


# --------------------------------------------------------------------------- #
# Helper Functions
# --------------------------------------------------------------------------- #
def is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not math.isnan(value)


def fmt_rp(value: float | None) -> str:
    return f"Rp {value:,.0f}" if is_num(value) else "N/A"


def fmt_pct(value: float | None) -> str:
    return f"{value:+.2f}%" if is_num(value) else "N/A"


def fmt_volume(value: float | None) -> str:
    if not is_num(value):
        return "N/A"
    for divisor, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= divisor:
            return f"{value / divisor:,.1f}{suffix}"
    return f"{value:,.0f}"


def escape_md(text: str) -> str:
    """Escape Telegram legacy-Markdown control characters in untrusted text."""
    return re.sub(r"([_*`\[])", r"\\\1", text)


def clean_text(raw: str | None, limit: int = 220) -> str:
    text = re.sub(r"<[^>]+>", " ", raw or "")
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + "…"
    return text


def load_watchlist_entry(ticker: str) -> dict[str, Any] | None:
    if not WATCHLIST_PATH.exists():
        return None
    try:
        data = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
        stocks = data.get("stocks", []) if isinstance(data, dict) else data
        for s in stocks:
            if str(s.get("ticker", "")).strip().upper() == ticker:
                return s
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not read watchlist.json: %s", exc)
    return None


def gemini_models() -> list[str]:
    models = [GEMINI_MODEL]
    if GEMINI_FALLBACK_MODEL.lower() != "none" and GEMINI_FALLBACK_MODEL not in models:
        models.append(GEMINI_FALLBACK_MODEL)
    return models


def call_gemini(prompt: str, system_instruction: str = "", attempts: int = 3) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(system_instruction=system_instruction) if system_instruction else None

    last_exc: Exception | None = None
    for model in gemini_models():
        for attempt in range(1, attempts + 1):
            try:
                response = client.models.generate_content(
                    model=model, contents=prompt, config=config
                )
                text = (response.text or "").strip()
                if text:
                    return text
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                log.warning("Gemini %s attempt %d/%d failed: %s", model, attempt, attempts, exc)
                if isinstance(exc, genai_errors.ClientError) and getattr(exc, "code", None) != 429:
                    break
                if attempt < attempts:
                    time.sleep(3 * attempt)
    raise RuntimeError(f"Gemini call failed on {gemini_models()}") from last_exc


# --------------------------------------------------------------------------- #
# Analyst Nodes
# --------------------------------------------------------------------------- #
def technical_analyst(state: AgentState) -> dict[str, Any]:
    symbol = state["symbol"]
    log.info("Running Technical Analyst for %s...", symbol)
    tech: dict[str, Any] = {
        "price": None, "change_1d": None, "change_5d": None,
        "sma_20": None, "sma_50": None, "sma_200": None, "ema_10": None,
        "rsi_14": None, "macd_line": None, "macd_signal": None, "macd_hist": None,
        "atr_14": None, "high_52w": None, "low_52w": None,
        "dist_52w_high_pct": None, "dist_52w_low_pct": None,
    }
    as_of_str = datetime.now(WIB).strftime("%Y-%m-%d")
    quote_freshness = "Data harga belum tersedia"
    ohlcv_records: list[dict[str, Any]] = []

    try:
        df = yf.Ticker(symbol).history(period="2y", interval="1d", auto_adjust=False, actions=False)
        if df is not None and not df.empty and "Close" in df.columns:
            df = df.dropna(subset=["Close"])
            if "Volume" in df.columns and (df["Volume"] > 0).any():
                df = df[df["Volume"] > 0]

            closes = df["Close"].astype(float)
            highs = df["High"].astype(float) if "High" in df.columns else closes
            lows = df["Low"].astype(float) if "Low" in df.columns else closes

            price = float(closes.iloc[-1])
            tech["price"] = price
            as_of_str = df.index[-1].strftime("%Y-%m-%d")
            today_wib = datetime.now(WIB).strftime("%Y-%m-%d")
            if as_of_str == today_wib:
                quote_freshness = f"Bar harian {as_of_str} (data Yahoo Finance bersifat delayed, bukan real-time)"
            else:
                quote_freshness = f"Penutupan terakhir per {as_of_str} (di luar sesi / data belum ter-update ke hari ini)"

            if {"Open", "High", "Low", "Close"}.issubset(df.columns):
                cols_keep = ["Open", "High", "Low", "Close"] + (["Volume"] if "Volume" in df.columns else [])
                df_tail = df[cols_keep].tail(520)
                ohlcv_records = []
                for idx_dt, row in df_tail.iterrows():
                    rec: dict[str, Any] = {
                        "Date": idx_dt.strftime("%Y-%m-%d") if hasattr(idx_dt, "strftime") else str(idx_dt)[:10]
                    }
                    for k, v in row.items():
                        rec[str(k)] = float(v)
                    ohlcv_records.append(rec)

            if len(closes) >= 2:
                prev = float(closes.iloc[-2])
                tech["change_1d"] = (price - prev) / prev * 100 if prev > 0 else 0.0
            if len(closes) >= 6:
                prev_5d = float(closes.iloc[-6])
                tech["change_5d"] = (price - prev_5d) / prev_5d * 100 if prev_5d > 0 else 0.0

            # Technical indicators via pandas_ta
            tech["sma_20"] = float(ta.sma(closes, length=20).iloc[-1]) if len(closes) >= 20 else None
            tech["sma_50"] = float(ta.sma(closes, length=50).iloc[-1]) if len(closes) >= 50 else None
            tech["sma_200"] = float(ta.sma(closes, length=200).iloc[-1]) if len(closes) >= 200 else None
            tech["ema_10"] = float(ta.ema(closes, length=10).iloc[-1]) if len(closes) >= 10 else None
            tech["rsi_14"] = float(ta.rsi(closes, length=14).iloc[-1]) if len(closes) >= 14 else None

            if len(closes) >= 30:
                macd_df = ta.macd(closes)
                if macd_df is not None and not macd_df.empty:
                    tech["macd_line"] = float(macd_df["MACD_12_26_9"].iloc[-1])
                    tech["macd_signal"] = float(macd_df["MACDs_12_26_9"].iloc[-1])
                    tech["macd_hist"] = float(macd_df["MACDh_12_26_9"].iloc[-1])

            if len(df) >= 14:
                atr_s = ta.atr(highs, lows, closes, length=14)
                if atr_s is not None and not atr_s.empty:
                    tech["atr_14"] = float(atr_s.iloc[-1])

            # 52-week High/Low (last ~252 trading bars)
            high_52w = float(highs.tail(252).max())
            low_52w = float(lows.tail(252).min())
            tech["high_52w"] = high_52w
            tech["low_52w"] = low_52w
            if high_52w > 0:
                tech["dist_52w_high_pct"] = (price - high_52w) / high_52w * 100
            if low_52w > 0:
                tech["dist_52w_low_pct"] = (price - low_52w) / low_52w * 100
    except Exception as exc:  # noqa: BLE001
        log.warning("Technical analysis failed for %s: %s", symbol, exc)

    return {
        "technical": tech,
        "as_of": as_of_str,
        "quote_freshness": quote_freshness,
        "ohlcv_records": ohlcv_records,
    }


def fundamentals_analyst(state: AgentState) -> dict[str, Any]:
    symbol = state["symbol"]
    log.info("Running Fundamentals Analyst for %s...", symbol)
    fund: dict[str, Any] = {
        "company_name": state.get("ticker", ""),
        "sector": "N/A", "industry": "N/A",
        "market_cap_t": None, "pe": None, "forward_pe": None, "pbv": None,
        "roe": None, "der": None, "div_yield": None,
        "revenue_growth": None, "earnings_growth": None,
    }

    try:
        info = yf.Ticker(symbol).info or {}
        fund["company_name"] = info.get("longName") or info.get("shortName") or state["ticker"]
        fund["sector"] = info.get("sector") or "N/A"
        fund["industry"] = info.get("industry") or "N/A"

        mcap = info.get("marketCap")
        if is_num(mcap) and mcap > 0:
            fund["market_cap_t"] = round(float(mcap) / 1e12, 1)  # Trillion IDR

        pe = info.get("trailingPE")
        if is_num(pe) and pe > 0:
            fund["pe"] = round(float(pe), 2)
        f_pe = info.get("forwardPE")
        if is_num(f_pe) and f_pe > 0:
            fund["forward_pe"] = round(float(f_pe), 2)

        raw_pbv = info.get("priceToBook")
        if is_num(raw_pbv) and raw_pbv > 0:
            # Fix USD/IDR currency mismatch for miners/energy (MDKA, DSSA, CUAN)
            if info.get("financialCurrency") == "USD" or raw_pbv > 500:
                fund["pbv"] = round(float(raw_pbv) / 18000.0, 2)
            else:
                fund["pbv"] = round(float(raw_pbv), 2)

        roe = info.get("returnOnEquity")
        if is_num(roe):
            fund["roe"] = round(float(roe) * 100, 2)

        der = info.get("debtToEquity")
        if is_num(der):
            fund["der"] = round(float(der) / 100, 2)

        div_y = info.get("dividendYield")
        if is_num(div_y):
            fund["div_yield"] = round(float(div_y) if float(div_y) > 1.0 else float(div_y) * 100, 2)

        rev_g = info.get("revenueGrowth")
        if is_num(rev_g):
            fund["revenue_growth"] = round(float(rev_g) * 100, 2)

        earn_g = info.get("earningsGrowth")
        if is_num(earn_g):
            fund["earnings_growth"] = round(float(earn_g) * 100, 2)
    except Exception as exc:  # noqa: BLE001
        log.warning("Fundamentals analysis failed for %s: %s", symbol, exc)

    return {
        "fundamentals": fund,
        "company_name": fund["company_name"],
        "sector": fund["sector"],
    }


def news_analyst(state: AgentState) -> dict[str, Any]:
    ticker = state["ticker"]
    log.info("Running News Analyst for %s...", ticker)
    news_items: list[dict[str, Any]] = []

    # Emitent-specific RSS search
    url = f"https://news.google.com/rss/search?q={ticker}+saham+indonesia&hl=id&gl=ID&ceid=ID:id"
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=HTTP_TIMEOUT)
        if resp.ok:
            feed = feedparser.parse(resp.content)
            for entry in feed.entries[:6]:
                title = clean_text(entry.get("title"), 180)
                title = re.split(r"\s+-\s+Bisnis|\s+-\s+CNBC|\s+-\s+Kontan|\s+-\s+Detik", title)[0].strip()
                if title:
                    tags = tag_news_headline(title)
                    news_items.append({"title": title, "tags": tags})
    except Exception as exc:  # noqa: BLE001
        log.warning("News fetch failed for %s: %s", ticker, exc)

    # Check unusual move without news
    change_1d = state.get("technical", {}).get("change_1d")
    unusual_move_note = ""
    if is_num(change_1d) and abs(float(change_1d)) >= 3.0 and not news_items:
        unusual_move_note = (
            f"Pergerakan tajam ({float(change_1d):+.2f}%) tanpa berita RSS terbaru — "
            "waspadai pengumuman keterbukaan informasi / UMA BEI."
        )

    # Macro IHSG context
    macro_context = {"ihsg_close": None, "ihsg_change": None}
    try:
        ihsg_df = yf.Ticker("^JKSE").history(period="5d")
        if ihsg_df is not None and len(ihsg_df) >= 2:
            c = float(ihsg_df["Close"].iloc[-1])
            p = float(ihsg_df["Close"].iloc[-2])
            macro_context["ihsg_close"] = c
            macro_context["ihsg_change"] = (c - p) / p * 100 if p > 0 else 0.0
    except Exception as exc:  # noqa: BLE001
        log.warning("Macro IHSG fetch failed: %s", exc)

    return {
        "news": news_items,
        "macro_context": macro_context,
        "unusual_move_note": unusual_move_note,
    }


def volume_flow_analyst(state: AgentState) -> dict[str, Any]:
    symbol = state["symbol"]
    log.info("Running Volume & Flow Analyst for %s...", symbol)
    flow: dict[str, Any] = {
        "vol_last": None, "vol_5d_ma": None, "vol_20d_ma": None,
        "vol_ratio_20d": None, "flow_diagnosis": "Netral",
    }

    try:
        df = yf.Ticker(symbol).history(period="60d", interval="1d")
        if df is not None and "Volume" in df.columns:
            volumes = df["Volume"].dropna().astype(float)
            if len(volumes) >= 20:
                vol_last = float(volumes.iloc[-1])
                vol_5d = float(volumes.iloc[-5:].mean())
                vol_20d = float(volumes.iloc[-20:].mean())

                flow["vol_last"] = vol_last
                flow["vol_5d_ma"] = vol_5d
                flow["vol_20d_ma"] = vol_20d

                if vol_20d > 0:
                    ratio = vol_last / vol_20d
                    flow["vol_ratio_20d"] = round(ratio, 2)
                    if ratio >= 1.6:
                        flow["flow_diagnosis"] = "Akumulasi Kuat (Volume Surge)"
                    elif ratio >= 1.15:
                        flow["flow_diagnosis"] = "Akumulasi Sedang"
                    elif ratio <= 0.65:
                        flow["flow_diagnosis"] = "Volume Mengering / Sepi"
                    else:
                        flow["flow_diagnosis"] = "Aktivitas Normal / Netral"
    except Exception as exc:  # noqa: BLE001
        log.warning("Volume flow analysis failed for %s: %s", symbol, exc)

    return {"volume_flow": flow}


# --------------------------------------------------------------------------- #
# Debate & Synthesis Nodes
# --------------------------------------------------------------------------- #
def researcher_debate_node(state: AgentState) -> dict[str, Any]:
    ticker = state["ticker"]
    log.info("Executing Bull vs Bear Researcher Debate for %s...", ticker)
    t = state.get("technical", {})
    f = state.get("fundamentals", {})
    v = state.get("volume_flow", {})
    news_titles = "\n".join([f"- {n['title']}" for n in state.get("news", [])[:5]]) or "- Berita umum pasar."

    prompt = f"""\
Anda adalah tim analis riset institusional pasar modal Indonesia yang bertugas mendebat saham {ticker} ({state.get('company_name', '')}).
Data Pasar:
- Harga: Rp {t.get('price')} (1D: {t.get('change_1d')}%, 5D: {t.get('change_5d')}%)
- Teknikal: SMA20: {t.get('sma_20')}, SMA50: {t.get('sma_50')}, SMA200: {t.get('sma_200')}, RSI: {t.get('rsi_14')}, ATR: {t.get('atr_14')}
- Valuasi: P/E: {f.get('pe')}x, PBV: {f.get('pbv')}x, ROE: {f.get('roe')}%, DER: {f.get('der')}x, Div Yield: {f.get('div_yield')}%
- Arus Volume: {v.get('flow_diagnosis')} (Ratio: {v.get('vol_ratio_20d')}x)
- Berita Terkini:
{news_titles}

Tulis debat berbasis bukti yang tajam dalam format JSON persis seperti berikut:
{{
  "bull_thesis": "3-4 poin peluru (•) alasan terkuat mengapa saham ini menarik dibeli (katalis, valuasi murah, momentum volume, atau peluang teknikal).",
  "bear_thesis": "3-4 poin peluru (•) risiko penurunan terkuat (valuasi mahal/value trap, resistance teknikal, utang, atau risiko makro/sektoral)."
}}
Output HANYA JSON murni tanpa markdown code block.
"""
    bull_thesis = "• Valuasi relatif atraktif dengan fundamental solid.\n• Momentum harga berkonsolidasi di atas area support."
    bear_thesis = "• Waspadai volatilitas pasar dan tekanan jual asing jangka pendek.\n• Resistensi teknikal belum ditembus secara meyakinkan."

    try:
        raw = call_gemini(prompt)
        cleaned = re.sub(r"^```json\s*|\s*```$", "", raw.strip(), flags=re.M)
        parsed = json.loads(cleaned)
        bull_thesis = parsed.get("bull_thesis", bull_thesis)
        bear_thesis = parsed.get("bear_thesis", bear_thesis)
    except Exception as exc:  # noqa: BLE001
        log.warning("Debate synthesis failed; using fallback thesis: %s", exc)

    return {"bull_thesis": bull_thesis, "bear_thesis": bear_thesis}


def select_best_signal(
    signals: list[dict[str, Any]],
    backtest_by_strategy: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Select active signal by best backtested expectancy (or highest R:R when no backtest exists)."""
    if not signals:
        return None, None
    bt_map = backtest_by_strategy or {}

    def _score(sig: dict[str, Any]) -> tuple[int, float, float]:
        s_name = str(sig.get("strategy") or "")
        bt = bt_map.get(s_name)
        has_bt = 1 if (isinstance(bt, dict) and (bt.get("trade_count") or 0) > 0) else 0
        exp = float(bt.get("expectancy_r") or 0.0) if has_bt else 0.0
        rr = float(sig.get("risk_reward_ratio") or 0.0)
        return (has_bt, exp, rr)

    chosen = max(signals, key=_score)
    chosen_bt = bt_map.get(str(chosen.get("strategy") or ""))
    return chosen, chosen_bt


def strategy_node(state: AgentState) -> dict[str, Any]:
    """Run all registered deterministic strategies on ticker OHLCV and attach backtest stats."""
    ticker = state["ticker"]
    log.info("Evaluating deterministic strategies for %s...", ticker)
    records = state.get("ohlcv_records") or []
    if not records:
        return {
            "strategy_signals": [],
            "selected_signal": None,
            "strategy_backtest": None,
            "trigger_hints": [],
        }

    df = pd.DataFrame(records)
    active_signals: list[dict[str, Any]] = []
    bt_by_strategy: dict[str, dict[str, Any]] = {}
    trigger_hints: list[str] = []

    for strat in get_registered_strategies():
        sig = strat.evaluate(df)
        if sig is not None:
            sig_dict = sig.to_dict()
            active_signals.append(sig_dict)
            bt_stats = load_latest_backtest_stats(sig.strategy)
            if bt_stats:
                bt_by_strategy[sig.strategy] = bt_stats
        else:
            hint = strat.nearest_trigger_hint(df)
            if hint:
                trigger_hints.append(hint)

    chosen, chosen_bt = select_best_signal(active_signals, bt_by_strategy)
    return {
        "strategy_signals": active_signals,
        "selected_signal": chosen,
        "strategy_backtest": chosen_bt,
        "trigger_hints": trigger_hints,
    }


def _detect_news_risk_veto(news_items: list[dict[str, Any]] | None) -> tuple[bool, str]:
    """Deterministic fallback safety veto for UMA, suspension, default/PKPU, or severe news risks."""
    for item in news_items or []:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "")
        tags = {str(t).upper() for t in (item.get("tags") or [])}
        if "UMA/SUSPENSI" in tags or re.search(r"\b(?:suspensi|suspend|uma|unusual market|pkpu|gagal bayar|pailit)\b", title, re.I):
            return True, f"Terdeteksi sentimen risiko regulasi/perdagangan pada berita: {title}"
    return False, ""


def _fmt_backtest_summary_id(bt: dict[str, Any] | None) -> str:
    if not isinstance(bt, dict) or not (bt.get("trade_count") or 0) or not is_num(bt.get("expectancy_r")):
        return "Status: belum teruji (0 transaksi backtest tersimpan — rating dibatasi maks. HOLD)."

    n = int(bt.get("trade_count") or 0)
    wr = float(bt.get("win_rate_pct") or 0.0)
    avg_r = float(bt.get("avg_r") or 0.0)
    exp_r = float(bt.get("expectancy_r") or 0.0)
    pf = bt.get("profit_factor")
    pf_txt = f"{float(pf):.2f}" if is_num(pf) else ("inf" if pf is None else "N/A")
    split_txt = "OOS" if bt.get("split_label") == "out_of_sample" else "Keseluruhan"
    w_start = str(bt.get("window_start") or "").strip()
    w_end = str(bt.get("window_end") or "").strip()
    date_txt = f" {w_start} s/d {w_end}" if (w_start and w_end) else ""

    if n < 30 and exp_r <= 0.0:
        return (
            f"Status: belum teruji & ekspektasi negatif — Diuji pada {n} transaksi ({split_txt}{date_txt}, < 30 sampel minimum), "
            f"win rate {wr:.1f}%, avg R {avg_r:+.3f}R, expectancy {exp_r:+.3f}R, PF {pf_txt} (rating maks. HOLD)."
        )
    if n < 30:
        return (
            f"Status: belum teruji (sampel < 30 transaksi) — Diuji pada {n} transaksi ({split_txt}{date_txt}), "
            f"win rate {wr:.1f}%, avg R {avg_r:+.3f}R, expectancy {exp_r:+.3f}R, PF {pf_txt} (rating maks. HOLD)."
        )
    if exp_r <= 0.0:
        return (
            f"Status: ekspektasi negatif — Diuji pada {n} transaksi ({split_txt}{date_txt}), "
            f"win rate {wr:.1f}%, avg R {avg_r:+.3f}R, expectancy {exp_r:+.3f}R, PF {pf_txt} (rating maks. HOLD)."
        )
    return (
        f"Diuji pada {n} transaksi ({split_txt}{date_txt}), "
        f"win rate {wr:.1f}%, avg R {avg_r:+.2f}R "
        f"(expectancy {exp_r:+.2f}R, PF {pf_txt})."
    )


def trader_proposal_node(state: AgentState) -> dict[str, Any]:
    ticker = state["ticker"]
    log.info("Research Manager & Trader assembling deterministic Trade Proposal for %s...", ticker)
    t = state.get("technical", {})
    price_missing = not is_num(t.get("price"))
    price = float(t["price"]) if not price_missing else 1000.0
    atr = float(t.get("atr_14") or price * 0.03)
    records = state.get("ohlcv_records") or []
    news_items = state.get("news") or []
    all_tags = sorted({tag for n in news_items for tag in (n.get("tags") or [])})
    news_block = "\n".join(
        f"- [{'/'.join(n.get('tags') or [])}] {n.get('title', '')}"
        for n in news_items[:5]
    ) or "- Belum ada berita spesifik terbaru."

    signals = list(state.get("strategy_signals") or [])
    trigger_hints = list(state.get("trigger_hints") or [])
    risk_cfg = resolve_risk_config(state.get("budget_input"))

    det_veto, det_veto_reason = _detect_news_risk_veto(news_items)

    # Branch 1: Data failure fallback (only when price is missing or OHLCV history is too short without injected signals)
    if price_missing or (len(records) < 30 and not signals):
        if price_missing:
            plan_dict = {
                "action": "Fallback (Data Harga Tidak Tersedia)",
                "strategy": None,
                "strategy_display": None,
                "has_active_setup": False,
                "is_fallback": True,
                "entry_range": "N/A (Data harga tidak tersedia)",
                "entry_low": 0.0,
                "entry_high": 0.0,
                "entry_mid": 0.0,
                "target_price": 0.0,
                "stop_loss": 0.0,
                "risk_reward_ratio": 0.0,
                "rationale": [],
                "invalidation": "",
                "max_holding_days": 0,
                "explanation": "Data harga pasar terkini gagal ditarik sehingga setup strategi tidak dapat dievaluasi.",
                "key_catalyst": "Menunggu pemulihan feed harga Yahoo Finance.",
                "primary_risk": "Ketidaktersediaan kuotasi harga menyulitkan validasi risiko.",
                "veto": det_veto,
                "veto_reason": det_veto_reason,
                "nearest_trigger": "",
            }
            risk_check = {
                "verdict": "BLOCK",
                "reasons": ["Data harga pasar terkini tidak tersedia dari Yahoo Finance."],
                "warnings": ([f"Veto Berita: {det_veto_reason}"] if det_veto else []),
                "budget_idr": risk_cfg.budget_idr,
                "is_custom_budget": risk_cfg.is_custom_budget,
                "max_risk_pct": risk_cfg.max_risk_pct,
                "max_risk_idr": risk_cfg.budget_idr * risk_cfg.max_risk_pct / 100.0,
                "live_rr": 0.0,
                "lots": 0,
                "shares": 0,
                "order_value_idr": 0.0,
                "max_loss_idr": 0.0,
                "limiting_factor": "data harga tidak tersedia",
            }
            return {"trader_plan": plan_dict, "risk_check": risk_check, "selected_signal": None, "strategy_backtest": None}

        # Incomplete OHLCV (< 30 bars) deterministic ATR fallback, explicitly labeled
        raw_tp = round(price + (1.8 * atr), 0)
        raw_sl = round(max(1.0, price - (1.0 * atr)), 0)
        raw_el = round(max(1.0, price - 0.5 * atr), 0)
        norm = validate_and_normalize_plan(raw_el, price, raw_tp, raw_sl, current_price=price, atr=atr)
        risk_check = size_idx_position(
            entry_price=norm["entry_mid"],
            stop_loss=norm["stop_loss"],
            target_price=norm["target_price"],
            current_price=price,
            config=risk_cfg,
        )
        plan_dict = {
            "action": "Fallback Deterministik ATR (Data OHLCV Tidak Lengkap)",
            "strategy": "atr_fallback",
            "strategy_display": "Fallback ATR (Data Historis < 30 Bar)",
            "has_active_setup": True,
            "is_fallback": True,
            "entry_range": norm["entry_range"],
            "entry_low": norm["entry_low"],
            "entry_high": norm["entry_high"],
            "entry_mid": norm["entry_mid"],
            "target_price": norm["target_price"],
            "stop_loss": norm["stop_loss"],
            "risk_reward_ratio": norm["risk_reward_ratio"],
            "rationale": [f"Mode fallback ATR digunakan karena bar OHLCV historis hanya {len(records)} (< 30 bar)."],
            "invalidation": f"Penutupan di bawah batas Stop Loss fallback Rp {norm['stop_loss']:,.0f}.",
            "max_holding_days": 10,
            "explanation": "Menggunakan batas volatilitas ATR deterministik karena data historis belum mencukupi untuk sinyal SMA50/SMA200.",
            "key_catalyst": "Menunggu kecukupan data historis dan konfirmasi katalis berita.",
            "primary_risk": "Penembusan ke bawah stop loss volatilitas ATR.",
            "veto": det_veto,
            "veto_reason": det_veto_reason,
            "nearest_trigger": "",
        }
        return {"trader_plan": plan_dict, "risk_check": risk_check, "selected_signal": None, "strategy_backtest": None}

    # Branch 2: Active deterministic strategy signal(s)
    if signals:
        bt_map: dict[str, dict[str, Any]] = {}
        for s in signals:
            s_name = str(s.get("strategy") or "")
            if s_name and s_name not in bt_map:
                loaded_bt = (
                    state.get("strategy_backtest")
                    if isinstance(state.get("strategy_backtest"), dict) and state["strategy_backtest"].get("strategy") == s_name
                    else load_latest_backtest_stats(s_name)
                )
                if loaded_bt:
                    bt_map[s_name] = loaded_bt

        chosen, chosen_bt = select_best_signal(signals, bt_map)
        assert chosen is not None

        norm = validate_and_normalize_plan(
            entry_low=float(chosen["entry_low"]),
            entry_high=float(chosen["entry_high"]),
            target_price=float(chosen["target_price"]),
            stop_loss=float(chosen["stop_loss"]),
            current_price=price,
            atr=atr,
        )
        risk_check = size_idx_position(
            entry_price=norm["entry_mid"],
            stop_loss=norm["stop_loss"],
            target_price=norm["target_price"],
            current_price=price,
            config=risk_cfg,
        )

        bt_line = _fmt_backtest_summary_id(chosen_bt)
        rationale_txt = "\n".join(f"- {r}" for r in (chosen.get("rationale") or []))
        prompt = f"""\
Anda adalah Research Manager institusional pasar modal Indonesia yang menilai setup strategi kuantitatif untuk {ticker}.
ATURAN KETAT: Anda DILARANG keras mengubah, menghitung ulang, atau mengusulkan angka harga Entry, Stop Loss, maupun Target Profit baru. Fokus HANYA menjelaskan setup yang sudah ditentukan strategi serta menilai apakah ada risiko berita fatal (Veto).

Setup Aktif ({chosen.get('display_name')}):
- Entry Strategi (terkunci): {norm['entry_range']}
- Stop Loss (terkunci): Rp {norm['stop_loss']:,.0f}
- Target Profit (terkunci): Rp {norm['target_price']:,.0f} (R:R 1:{norm['risk_reward_ratio']:.2f})
- Invalidasi: {chosen.get('invalidation')}
- Fakta Sinyal:
{rationale_txt}
- Statistik Backtest: {bt_line}
- Tag Berita Terdeteksi: {', '.join(all_tags) if all_tags else 'Tidak ada tag risiko khusus'}
- Judul Berita:
{news_block}
- Bull Thesis: {state.get('bull_thesis', '')}
- Bear Thesis: {state.get('bear_thesis', '')}

Nilai VETO = true apabila berita menunjukkan risiko material (misal UMA/SUSPENSI, penghentian perdagangan, PKPU/gagal bayar, right issue sangat dilutif, atau rugi bersih memburuk tajam).
Hasilkan JSON valid persis sesuai schema ini:
{{
  "explanation": "1-2 kalimat ringkas menjelaskan mengapa setup strategi ini muncul dan konteks pasarnya.",
  "key_catalyst": "1 kalimat katalis pendukung utama.",
  "primary_risk": "1 kalimat risiko utama yang perlu diwaspadai.",
  "veto": false,
  "veto_reason": ""
}}
Output HANYA JSON murni.
"""
        commentary = TraderCommentary(
            explanation="; ".join(chosen.get("rationale") or ["Setup memenuhi aturan strategi deterministik."]),
            key_catalyst="Momentum teknikal sejalan dengan struktur aturan strategi dan likuiditas BEI.",
            primary_risk=str(chosen.get("invalidation") or "Penembusan ke bawah batas Stop Loss strategi."),
            veto=det_veto,
            veto_reason=det_veto_reason,
        )
        try:
            raw = call_gemini(prompt)
            cleaned = re.sub(r"^```json\s*|\s*```$", "", raw.strip(), flags=re.M)
            parsed = json.loads(cleaned)
            commentary = TraderCommentary.model_validate(parsed)
        except Exception as exc:  # noqa: BLE001
            log.warning("Trader commentary Gemini call failed; using deterministic explanation: %s", exc)

        final_veto = bool(commentary.veto or det_veto)
        final_veto_reason = (commentary.veto_reason or "").strip() or det_veto_reason
        if final_veto and final_veto_reason:
            risk_check.setdefault("warnings", []).append(f"Veto Berita/Risiko: {final_veto_reason}")

        strat_disp = str(chosen.get("display_name") or chosen.get("strategy") or "Strategi")
        action_label = f"Tahan / Veto Risiko ({strat_disp})" if final_veto else f"Eksekusi Terencana ({strat_disp})"

        plan_dict = {
            "action": action_label,
            "strategy": chosen.get("strategy"),
            "strategy_display": strat_disp,
            "has_active_setup": True,
            "is_fallback": False,
            "entry_range": norm["entry_range"],
            "entry_low": norm["entry_low"],
            "entry_high": norm["entry_high"],
            "entry_mid": norm["entry_mid"],
            "target_price": norm["target_price"],
            "stop_loss": norm["stop_loss"],
            "secondary_target_price": chosen.get("secondary_target_price"),
            "risk_reward_ratio": norm["risk_reward_ratio"],
            "rationale": list(chosen.get("rationale") or []),
            "invalidation": str(chosen.get("invalidation") or ""),
            "max_holding_days": int(chosen.get("max_holding_days") or 10),
            "explanation": commentary.explanation,
            "key_catalyst": commentary.key_catalyst,
            "primary_risk": commentary.primary_risk,
            "veto": final_veto,
            "veto_reason": final_veto_reason if final_veto else "",
            "nearest_trigger": "",
        }
        return {
            "trader_plan": plan_dict,
            "risk_check": risk_check,
            "selected_signal": chosen,
            "strategy_backtest": chosen_bt,
        }

    # Branch 3: No active strategy signal (produce action "Tidak ada setup aktif" with NO invented entry/SL/TP)
    trigger_text = " | ".join(trigger_hints) if trigger_hints else "Tunggu konfirmasi Pullback Uptrend atau Breakout 20D dengan volume tervalidasi."
    explanation_no_setup = (
        f"Belum ada setup strategi deterministik yang aktif pada {ticker} saat ini. "
        f"{trigger_text}"
    )
    risk_check = {
        "verdict": "BLOCK",
        "reasons": ["Tidak ada setup strategi deterministik yang aktif saat ini; level Entry/SL/TP tidak dibuat sembarangan."],
        "warnings": ([f"Veto Berita/Risiko: {det_veto_reason}"] if det_veto else []),
        "budget_idr": risk_cfg.budget_idr,
        "is_custom_budget": risk_cfg.is_custom_budget,
        "max_risk_pct": risk_cfg.max_risk_pct,
        "max_risk_idr": risk_cfg.budget_idr * risk_cfg.max_risk_pct / 100.0,
        "live_rr": 0.0,
        "lots": 0,
        "shares": 0,
        "order_value_idr": 0.0,
        "max_loss_idr": 0.0,
        "limiting_factor": "tidak ada setup aktif",
    }
    plan_dict = {
        "action": "Tidak ada setup aktif",
        "strategy": None,
        "strategy_display": None,
        "has_active_setup": False,
        "is_fallback": False,
        "entry_range": "Tidak ada setup aktif",
        "entry_low": 0.0,
        "entry_high": 0.0,
        "entry_mid": 0.0,
        "target_price": 0.0,
        "stop_loss": 0.0,
        "risk_reward_ratio": 0.0,
        "rationale": [],
        "invalidation": "Menunggu terbentuknya setup valid sebelum menentukan batas invalidasi.",
        "max_holding_days": 0,
        "explanation": explanation_no_setup,
        "key_catalyst": "Pantau katalis berita serta konfirmasi volume bila harga mendekati level pemicu.",
        "primary_risk": det_veto_reason if det_veto else "Risiko whipsaw jika memaksakan entri di luar aturan strategi.",
        "veto": det_veto,
        "veto_reason": det_veto_reason,
        "nearest_trigger": trigger_text,
    }
    return {
        "trader_plan": plan_dict,
        "risk_check": risk_check,
        "selected_signal": None,
        "strategy_backtest": None,
    }


def time_machine_node(state: AgentState) -> dict[str, Any]:
    ticker = state["ticker"]
    log.info("Running IDX Swing Time Machine (10,000x replay) for %s...", ticker)
    records = state.get("ohlcv_records") or []
    plan = state.get("trader_plan", {})

    if not records:
        return {
            "time_machine": {"available": False, "reason": "Data historis OHLCV tidak tersedia."},
            "history_backtest": {"available": False, "reason": "Data historis OHLCV tidak tersedia."},
        }

    df = pd.DataFrame(records)
    entry = float(plan.get("entry_mid") or 0.0)
    stop = float(plan.get("stop_loss") or 0.0)
    target = float(plan.get("target_price") or 0.0)
    rr = float(plan.get("risk_reward_ratio") or 1.5)

    has_levels = entry > 0 and stop > 0 and target > entry
    if has_levels:
        tm_res = run_swing_time_machine(
            df=df,
            entry=entry,
            stop=stop,
            target=target,
            horizon_days=DEFAULT_HORIZON_DAYS,
            replays=DEFAULT_REPLAYS,
            seed=DEFAULT_SEED,
        )
    else:
        tm_res = {"available": False, "reason": "Tidak ada setup strategi aktif untuk disimulasikan."}

    hist_res = replay_historical_setup(
        df=df,
        target_r=max(1.0, min(3.0, rr if rr > 0 else 1.5)),
        horizon_days=DEFAULT_HORIZON_DAYS,
    )
    return {"time_machine": tm_res, "history_backtest": hist_res}


def derive_rule_based_rating(
    plan: dict[str, Any],
    risk: dict[str, Any],
    strategy_backtest: dict[str, Any] | None = None,
    time_machine: dict[str, Any] | None = None,
) -> tuple[str, str, str]:
    """Derive 5-tier rating, horizon, and allocation deterministically from setup rules, risk gate, backtest evidence, and veto."""
    tm = time_machine or {}
    veto = bool(plan.get("veto"))
    has_setup = bool(plan.get("has_active_setup", (float(plan.get("entry_mid") or 0) > 0))) and (
        plan.get("action") != "Tidak ada setup aktif"
    )
    hold_days = int(plan.get("max_holding_days") or 0)
    horizon_str = f"Maks. {hold_days} hari bursa (Swing Trade)" if hold_days > 0 else "Wait and See (Tunggu Konfirmasi)"

    if not has_setup:
        rating = "UNDERWEIGHT" if veto else "HOLD"
        alloc = "0 Lot (Tidak ada setup aktif — Wait and See)"
        return rating, horizon_str, alloc

    blocked = risk.get("verdict") != "PASS"
    tm_negative = bool(tm.get("available")) and ("Mengarah ke Stop Loss" in str(tm.get("verdict", "")))
    live_rr = float(risk.get("live_rr") or plan.get("risk_reward_ratio") or 0.0)

    trade_count = 0
    exp_r: float | None = None
    if isinstance(strategy_backtest, dict):
        trade_count = int(strategy_backtest.get("trade_count") or 0)
        if trade_count > 0 and is_num(strategy_backtest.get("expectancy_r")):
            exp_r = float(strategy_backtest["expectancy_r"])

    evidence_unproven = exp_r is None or trade_count < 30
    evidence_negative = exp_r is not None and exp_r <= 0.0

    # Evidence guardrail: missing stats, <30 trades, or <=0 expectancy caps rating at HOLD
    if blocked or evidence_unproven or evidence_negative:
        rating = "HOLD"
    elif exp_r >= 0.25 and live_rr >= 2.0 and not tm_negative:
        rating = "BUY"
    elif not tm_negative:
        rating = "OVERWEIGHT"
    else:
        rating = "HOLD"

    if veto:
        downgrade = {
            "BUY": "HOLD",
            "OVERWEIGHT": "UNDERWEIGHT",
            "HOLD": "UNDERWEIGHT",
        }
        rating = downgrade.get(rating, rating)

    if blocked or veto:
        alloc_prefix = "Tahan / 0 Lot" if veto else "0 Lot (Diblokir Risk Gatekeeper)"
        alloc = f"{alloc_prefix} — {risk.get('lots', 0)} Lot teoretis" if risk.get("lots") else alloc_prefix
    elif evidence_unproven or evidence_negative:
        alloc = f"Wait and See / 0 Lot (dibatasi bukti backtest — teoretis {risk.get('lots', 0)} Lot)" if risk.get("lots") else "Wait and See / 0 Lot"
    elif risk.get("lots"):
        alloc = f"{risk.get('lots', 0)} Lot (maks. {risk.get('max_risk_pct', 1.0):.1f}% risiko modal)"
    else:
        alloc = "Wait and See / 0 Lot"

    return rating, horizon_str, alloc


def portfolio_manager_node(state: AgentState) -> dict[str, Any]:
    ticker = state["ticker"]
    log.info("Portfolio Manager rendering rule-derived 5-Tier Decision for %s...", ticker)
    plan = state.get("trader_plan", {})
    risk = state.get("risk_check", {})
    tm = state.get("time_machine", {})
    t = state.get("technical", {})
    f = state.get("fundamentals", {})
    bt = state.get("strategy_backtest")

    locked_rating, time_horizon, allocation_advice = derive_rule_based_rating(
        plan=plan,
        risk=risk,
        strategy_backtest=bt,
        time_machine=tm,
    )

    tm_summary = "N/A"
    if tm.get("available"):
        tm_summary = (
            f"Target First: {tm['p_target']*100:.1f}%, Stop First: {tm['p_stop']*100:.1f}%, "
            f"Neither: {tm['p_neither']*100:.1f}%, Avg R: {tm['avg_r']:+.3f}R ({tm['verdict']})"
        )

    risk_summary = f"{risk.get('verdict', 'N/A')} | Saran Lot: {risk.get('lots', 0)} lot | R:R Live: {risk.get('live_rr', 'N/A')}x"
    if risk.get("reasons"):
        risk_summary += " | Alasan Blokir: " + "; ".join(risk["reasons"])

    bt_summary = _fmt_backtest_summary_id(bt)
    veto_note = f"YA ({plan.get('veto_reason')})" if plan.get("veto") else "Tidak"

    prompt = f"""\
Anda adalah Senior Portfolio Manager. Rating akhir sudah DIKUNCI oleh sistem aturan menjadi: *{locked_rating}*.
Tugas Anda HANYA menulis ringkasan strategis (2-3 kalimat padat dalam Bahasa Indonesia) yang menjelaskan keputusan *{locked_rating}* tersebut berdasarkan fakta berikut (JANGAN ubah rating atau sebutkan angka harga baru):

- Emiten: {ticker}
- Trader Action: {plan.get('action')} (Strategi: {plan.get('strategy_display') or 'Tidak ada'})
- Entry: {plan.get('entry_range')}, SL: Rp {plan.get('stop_loss')}, TP: Rp {plan.get('target_price')}
- Statistik Backtest: {bt_summary}
- Risk Gatekeeper: {risk_summary}
- Simulasi Time Machine: {tm_summary}
- Veto Berita/Risiko: {veto_note}
- Valuasi P/E: {f.get('pe')}x, PBV: {f.get('pbv')}x, RSI: {t.get('rsi_14')}

Hasilkan HANYA JSON valid:
{{
  "strategic_summary": "2-3 kalimat tajam menjelaskan alasan rating {locked_rating} sesuai fakta strategi, backtest, Time Machine, dan Risk Gate."
}}
"""
    has_setup = bool(plan.get("has_active_setup", (float(plan.get("entry_mid") or 0) > 0))) and (
        plan.get("action") != "Tidak ada setup aktif"
    )
    if not has_setup:
        default_summary = (
            f"Saat ini belum ada setup strategi aktif pada {ticker}, sehingga rating dikunci di {locked_rating}. "
            f"Bersikap sabar (Wait and See) hingga harga memenuhi kondisi pemicu strategi."
        )
    elif plan.get("veto"):
        default_summary = (
            f"Meskipun setup {plan.get('strategy_display') or 'strategi'} aktif, Veto risiko/berita "
            f"({plan.get('veto_reason') or 'sentimen material'}) menurunkan rating menjadi {locked_rating}. Utamakan proteksi modal."
        )
    elif risk.get("verdict") != "PASS":
        default_summary = (
            f"Setup {plan.get('strategy_display') or 'strategi'} aktif pada {ticker}, namun Risk Gatekeeper memblokir eksekusi "
            f"({'; '.join(risk.get('reasons', ['cek R:R & ukuran lot']))}), sehingga rating bertahan di {locked_rating}."
        )
    elif not isinstance(bt, dict) or int(bt.get("trade_count") or 0) < 30 or not is_num(bt.get("expectancy_r")) or float(bt.get("expectancy_r") or 0.0) <= 0.0:
        default_summary = (
            f"Setup {plan.get('strategy_display') or 'strategi'} pada {ticker} terdeteksi, namun bukti historis menunjukkan "
            f"{bt_summary} Oleh karena itu rating dibatasi di {locked_rating}."
        )
    else:
        default_summary = (
            f"Setup {plan.get('strategy_display') or 'strategi'} pada {ticker} lolos Risk Gatekeeper dengan R:R 1:{risk.get('live_rr', plan.get('risk_reward_ratio', 1.5))}. "
            f"{bt_summary} Rating dikunci di {locked_rating} dengan disiplin Stop Loss."
        )

    summary_text = default_summary
    try:
        raw = call_gemini(prompt)
        cleaned = re.sub(r"^```json\s*|\s*```$", "", raw.strip(), flags=re.M)
        parsed = json.loads(cleaned)
        summary_text = PortfolioSummaryOnly.model_validate(parsed).strategic_summary.strip() or default_summary
    except Exception as exc:  # noqa: BLE001
        log.warning("Portfolio manager summary Gemini call failed; using fallback summary: %s", exc)

    decision = PortfolioDecision(
        rating=locked_rating,
        time_horizon=time_horizon,
        allocation_advice=allocation_advice,
        strategic_summary=summary_text,
    )
    return {"portfolio_decision": decision.model_dump()}


def report_assembler_node(state: AgentState) -> dict[str, Any]:
    ticker = state["ticker"]
    t = state.get("technical", {})
    f = state.get("fundamentals", {})
    v = state.get("volume_flow", {})
    plan = state.get("trader_plan", {})
    risk = state.get("risk_check", {})
    tm = state.get("time_machine", {})
    hist = state.get("history_backtest", {})
    dec = state.get("portfolio_decision", {})
    news_items = state.get("news", [])

    news_text = ""
    for n in news_items[:4]:
        tags = n.get("tags") or []
        tag_prefix = f"[{'/'.join(tags)}] " if tags else ""
        news_text += f"• {escape_md(tag_prefix + n['title'])}\n"
    if not news_text:
        news_text = "• Belum ada berita spesifik terbaru hari ini.\n"
    if state.get("unusual_move_note"):
        news_text += f"• ⚡ *{escape_md(state['unusual_move_note'])}*\n"

    pe_str = f"{f['pe']}x" if is_num(f.get("pe")) else "N/A"
    pbv_str = f"{f['pbv']}x" if is_num(f.get("pbv")) else "N/A"
    vol_ratio_str = f"{v['vol_ratio_20d']}x" if is_num(v.get("vol_ratio_20d")) else "N/A"
    der_str = f"{f.get('der')}x" if is_num(f.get("der")) else "N/A"
    div_str = f"{f.get('div_yield')}%" if is_num(f.get("div_yield")) else "N/A"
    roe_str = f"{f.get('roe')}%" if is_num(f.get("roe")) else "N/A"
    rsi_str = f"{t.get('rsi_14'):.1f}" if is_num(t.get("rsi_14")) else "N/A"

    # Risk Gate & Position Sizing Block
    risk_block = ""
    if risk:
        gate_emoji = "✅" if risk.get("verdict") == "PASS" else "⛔"
        cap_label = "Modal Anda" if risk.get("is_custom_budget") else "Benchmark Rp 100 Jt"
        risk_block = (
            f"\n🛡️ *Risk Gatekeeper & Lot Sizing ({cap_label}):*\n"
            f"• *Status:* {gate_emoji} *{risk.get('verdict', 'N/A')}* (R:R Aktual: 1 : {risk.get('live_rr', plan.get('risk_reward_ratio', 'N/A'))})\n"
            f"• *Ukuran Maksimal:* *{risk.get('lots', 0)} Lot* ({risk.get('shares', 0):,} lembar ≈ {fmt_rp(risk.get('order_value_idr'))})\n"
            f"• *Maks. Rugi @ SL:* {fmt_rp(risk.get('max_loss_idr'))} (Batas {risk.get('max_risk_pct', 1.0):.1f}% = {fmt_rp(risk.get('max_risk_idr'))}, penentu: _{risk.get('limiting_factor', '-')}_)\n"
        )
        for r_txt in risk.get("reasons", []):
            risk_block += f"• ❌ _{escape_md(r_txt)}_\n"
        for w_txt in risk.get("warnings", []):
            risk_block += f"• ⚠️ _{escape_md(w_txt)}_\n"

    # Time Machine Block
    tm_block = ""
    if tm.get("available"):
        tm_block = (
            f"\n⏱️ *IDX Swing Time Machine ({tm['replays']:,}x Simulasi {tm['horizon_days']}H, seed {tm['seed']}):*\n"
            f"• Target Duluan: *{tm['p_target']*100:.1f}%* | Stop Duluan: *{tm['p_stop']*100:.1f}%* | Terbuka: {tm['p_neither']*100:.1f}%\n"
            f"• Probabilitas Hijau: {tm['p_green']*100:.1f}% | Rata-rata R: *{tm['avg_r']:+.3f}R* (Target {tm['r_target']}R)\n"
            f"• Proyeksi Tutup {tm['horizon_days']}H (90% rentang): {fmt_rp(tm['p5_close'])} – {fmt_rp(tm['p95_close'])} (Median: {fmt_rp(tm['median_close'])})\n"
            f"• *Verdict:* _{escape_md(tm['verdict'])}_\n"
        )
        for note in tm.get("notes", []):
            tm_block += f"  _{escape_md(note)}_\n"
    elif tm.get("reason"):
        tm_block = f"\n⏱️ *Time Machine:* _{escape_md(tm['reason'])}_\n"

    if hist.get("available") and hist.get("setups"):
        b20 = hist["setups"].get("breakout_20d", {})
        rma = hist["setups"].get("reclaim_ma20", {})
        tm_block += (
            f"• *Backtest Historis ({hist.get('sessions_checked', 0)} sesi):* "
            f"Breakout 20D {b20.get('triggered', 0)}x ({b20.get('target', 0)}T/{b20.get('stop', 0)}S, Avg {b20.get('avg_r', 0):+.2f}R) | "
            f"Reclaim MA20 {rma.get('triggered', 0)}x ({rma.get('target', 0)}T/{rma.get('stop', 0)}S, Avg {rma.get('avg_r', 0):+.2f}R)\n"
        )

    freshness = state.get("quote_freshness") or f"Per {state.get('as_of', '-')}"
    entry_ref_num = int(plan.get("entry_mid") or 0)
    lots_hint = risk.get("lots", 0) or 0
    sl_num = int(plan.get("stop_loss") or 0)
    tp_num = int(plan.get("target_price") or 0)

    if plan.get("action") == "Tidak ada setup aktif":
        footer_tip = "⏳ _Tidak ada setup strategi aktif — pantau area pemicu atau tunggu sinyal berikutnya._"
    elif entry_ref_num > 0 and risk.get("verdict") == "PASS" and lots_hint > 0 and not plan.get("veto"):
        footer_tip = f"💡 _Simulasi Paper Trade:_ `/paperbuy {ticker} {entry_ref_num} {lots_hint} {sl_num} {tp_num}`"
    elif entry_ref_num > 0:
        footer_tip = "⏳ _Risk Gate / Veto aktif — tunggu kondisi lebih aman atau perbaikan R:R sebelum entri._"
    else:
        footer_tip = "⚠️ _Data harga pasar belum tersedia untuk simulasi eksekusi._"

    # Strategy details & backtest block (always report backtest evidence status when a strategy is active)
    bt = state.get("strategy_backtest")
    strat_lines: list[str] = []
    if plan.get("strategy_display") or plan.get("strategy"):
        strat_label = plan.get("strategy_display") or plan.get("strategy")
        strat_lines.append(f"• *Strategi:* {escape_md(str(strat_label))}")
    for fact in (plan.get("rationale") or [])[:4]:
        strat_lines.append(f"  - {escape_md(str(fact))}")
    if (plan.get("strategy_display") or plan.get("strategy")) and not plan.get("is_fallback"):
        strat_lines.append(f"• *Backtest Strategi:* {escape_md(_fmt_backtest_summary_id(bt))}")
    if plan.get("invalidation"):
        hold_note = f" (time stop {plan['max_holding_days']}H)" if (plan.get("max_holding_days") or 0) > 0 else ""
        strat_lines.append(f"• *Invalidasi:* {escape_md(str(plan['invalidation']))}{hold_note}")
    if plan.get("explanation"):
        strat_lines.append(f"• *Penjelasan Setup:* {escape_md(str(plan['explanation']))}")
    if plan.get("nearest_trigger"):
        strat_lines.append(f"• *Pemicu Terdekat:* {escape_md(str(plan['nearest_trigger']))}")
    if plan.get("veto"):
        strat_lines.append(f"• 🚨 *VETO RISIKO:* {escape_md(str(plan.get('veto_reason') or 'Berita/risiko material terdeteksi'))}")
    strat_block = ("\n" + "\n".join(strat_lines)) if strat_lines else ""

    tp_display = fmt_rp(plan.get("target_price")) if (plan.get("target_price") or 0) > 0 else "N/A"
    sl_display = fmt_rp(plan.get("stop_loss")) if (plan.get("stop_loss") or 0) > 0 else "N/A"
    rr_display = f"1 : {plan.get('risk_reward_ratio', 0)}" if (plan.get("risk_reward_ratio") or 0) > 0 else "N/A"

    msg = f"""\
🔬 *DEEP-DIVE STOCK INTELLIGENCE: {ticker}*
*{escape_md(state.get('company_name', ticker))}* | Sektor: {escape_md(state.get('sector', 'N/A'))}
_{escape_md(freshness)}_
━━━━━━━━━━━━━━━━━━━━━
📊 *Snapshot Harga:* {fmt_rp(t.get('price'))} ({fmt_pct(t.get('change_1d'))} 1H | {fmt_pct(t.get('change_5d'))} 5H)
• *Teknikal:* RSI(14) {rsi_str} | SMA20 {fmt_rp(t.get('sma_20'))} | SMA50 {fmt_rp(t.get('sma_50'))} | SMA200 {fmt_rp(t.get('sma_200'))} | ATR(14) {fmt_rp(t.get('atr_14'))}
• *Valuasi:* P/E {pe_str} | PBV {pbv_str} | ROE {roe_str} | DER {der_str} | Div Yield {div_str}
• *Arus & Likuiditas:* {v.get('flow_diagnosis', 'N/A')} (Rasio {vol_ratio_str} vs 20H) | 52W: {fmt_rp(t.get('low_52w'))} - {fmt_rp(t.get('high_52w'))}

📰 *Katalis Berita Terkini:*
{news_text}
━━━━━━━━━━━━━━━━━━━━━
🐂 *Bull Researcher Thesis (Peluang Upside):*
{state.get('bull_thesis', '')}

🐻 *Bear Researcher Thesis (Risiko Downside):*
{state.get('bear_thesis', '')}

━━━━━━━━━━━━━━━━━━━━━
🎯 *Rencana Perdagangan (Trader Plan - Fraksi BEI):*
• *Rekomendasi:* *{plan.get('action', 'Hold')}*
• *Area Beli (Entry):* {plan.get('entry_range', 'N/A')}
• *Target Jual (TP):* {tp_display}
• *Batas Proteksi (SL):* {sl_display}
• *Risk/Reward Rencana:* {rr_display}{strat_block}
• *Katalis Utama:* {escape_md(plan.get('key_catalyst', ''))}
• *Risiko Utama:* {escape_md(plan.get('primary_risk', ''))}
{risk_block}{tm_block}
⚖️ *Keputusan Akhir Portfolio Manager:*
⭐ *RATING:* *{dec.get('rating', 'HOLD')}*
• *Horizon:* {dec.get('time_horizon', '1-4 minggu')}
• *Alokasi:* {escape_md(dec.get('allocation_advice', 'Maksimal 5%'))}
• *Kesimpulan Strategis:* {escape_md(dec.get('strategic_summary', ''))}
━━━━━━━━━━━━━━━━━━━━━
{footer_tip}
_Catatan: Stop Loss adalah rencana, bukan jaminan harga eksekusi saat gap/ARB._
"""
    return {"report_text": msg.strip()}


# --------------------------------------------------------------------------- #
# StateGraph Construction
# --------------------------------------------------------------------------- #
def build_deep_agent_graph() -> Any:
    workflow = StateGraph(AgentState)

    workflow.add_node("technical_analyst", technical_analyst)
    workflow.add_node("fundamentals_analyst", fundamentals_analyst)
    workflow.add_node("news_analyst", news_analyst)
    workflow.add_node("volume_flow_analyst", volume_flow_analyst)
    workflow.add_node("researcher_debate", researcher_debate_node)
    workflow.add_node("strategy_node", strategy_node)
    workflow.add_node("trader_proposal", trader_proposal_node)
    workflow.add_node("time_machine", time_machine_node)
    workflow.add_node("portfolio_manager", portfolio_manager_node)
    workflow.add_node("report_assembler", report_assembler_node)

    # Graph routing: 4 analysts -> debate -> deterministic strategy -> trader commentary -> time machine -> portfolio manager -> report
    workflow.add_edge(START, "technical_analyst")
    workflow.add_edge("technical_analyst", "fundamentals_analyst")
    workflow.add_edge("fundamentals_analyst", "news_analyst")
    workflow.add_edge("news_analyst", "volume_flow_analyst")
    workflow.add_edge("volume_flow_analyst", "researcher_debate")
    workflow.add_edge("researcher_debate", "strategy_node")
    workflow.add_edge("strategy_node", "trader_proposal")
    workflow.add_edge("trader_proposal", "time_machine")
    workflow.add_edge("time_machine", "portfolio_manager")
    workflow.add_edge("portfolio_manager", "report_assembler")
    workflow.add_edge("report_assembler", END)

    return workflow.compile()


# --------------------------------------------------------------------------- #
# Main Execution
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description="LangGraph Multi-Agent Deep Stock Analyzer for IDX")
    parser.add_argument("ticker", nargs="?", default="", help="Stock ticker to analyze (e.g. BBRI, ANTM, MDKA)")
    parser.add_argument("budget_pos", nargs="?", default="", help="Optional capital budget (e.g. 50jt)")
    parser.add_argument("--budget", default="", help="Capital budget override in IDR (e.g. 50jt, 100000000)")
    parser.add_argument("--dry-run", action="store_true", help="Print report without sending to Telegram")
    args = parser.parse_args()

    raw_ticker_env = args.ticker or os.getenv("TARGET_TICKER", "").strip() or "BBRI"
    ticker_part, inline_budget = split_ticker_and_budget(
        raw_ticker_env, args.budget or args.budget_pos or os.getenv("PORTFOLIO_BUDGET_IDR", "").strip()
    )
    ticker, symbol = normalize_ticker(ticker_part)

    dry_run = args.dry_run or os.getenv("DRY_RUN", "").strip().lower() in {"1", "true", "yes"}
    bot_token = os.getenv("BOT_TOKEN", "").strip()
    chat_id = os.getenv("CHAT_ID", "").strip()

    if not dry_run and not (bot_token and chat_id):
        log.error("BOT_TOKEN and CHAT_ID must be set (or use --dry-run / DRY_RUN=1).")
        return 1

    log.info("Starting Multi-Agent Deep Analysis for %s (%s)...", ticker, symbol)
    watchlist_entry = load_watchlist_entry(ticker)

    initial_state: AgentState = {
        "ticker": ticker,
        "symbol": symbol,
        "budget_input": inline_budget,
        "watchlist_entry": watchlist_entry,
    }

    graph = build_deep_agent_graph()
    final_state = graph.invoke(initial_state)

    report = final_state.get("report_text", "")
    if not report:
        log.error("Failed to generate deep report for %s", ticker)
        return 1

    try:
        exported = export_analysis_state(final_state)
        log.info("Exported structured JSON for %s -> %s", ticker, exported["latest"])
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to export structured JSON for %s: %s", ticker, exc)

    if dry_run:
        print("\n" + "=" * 60 + "\n" + report + "\n" + "=" * 60)
        return 0

    try:
        reply_markup = build_dashboard_reply_markup(os.getenv("DASHBOARD_URL"), ticker=ticker)
        send_telegram(report, bot_token, chat_id, reply_markup=reply_markup)
    except Exception as exc:  # noqa: BLE001
        log.error("Failed to send deep report to Telegram: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
