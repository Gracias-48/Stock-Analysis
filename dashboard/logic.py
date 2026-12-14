"""Pure data, indicator, and risk-sizing helpers for the Streamlit dashboard.

Kept strictly free of `streamlit` / `plotly` imports so unit tests run offline
using only the root runtime dependencies.
"""

from __future__ import annotations

import hmac
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

import pandas as pd

from idx_quant import RiskConfig, is_num, size_idx_position
from paper_ledger import evaluate_ledger_status

WIB = timezone(timedelta(hours=7), name="WIB")
INTERVAL_OPTIONS: tuple[str, ...] = ("5m", "1H", "4H", "1D")


def verify_password(input_pw: str | None, expected_pw: str | None) -> bool:
    """Fail-closed constant-time password verification."""
    expected = (expected_pw or "").strip()
    if not expected:
        return False
    candidate = input_pw or ""
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def build_raw_data_url(base_url: str, relative_path: str) -> str:
    """Join a configured data branch base URL with a relative JSON path safely."""
    clean_base = (base_url or "").strip().rstrip("/")
    if not clean_base:
        raise ValueError("data_base_url must be configured.")
    parsed = urlsplit(clean_base)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid data_base_url scheme/host: {clean_base!r}")

    clean_rel = (relative_path or "").strip().lstrip("/")
    if not clean_rel or ".." in Path(clean_rel).parts:
        raise ValueError(f"Invalid relative data path: {relative_path!r}")
    return f"{clean_base}/{clean_rel}"


def compute_watchlist_distances(
    watchlist: list[dict[str, Any]],
    quotes: dict[str, dict[str, Any]] | None = None,
    index_tickers: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Compute percentage distances from current price to buy_below, sell_above, and stop_loss."""
    q_map = {str(k).upper(): v for k, v in (quotes or {}).items() if isinstance(v, dict)}
    idx_map = {
        str(t.get("ticker", "")).upper(): t
        for t in (index_tickers or [])
        if isinstance(t, dict) and t.get("ticker")
    }

    rows: list[dict[str, Any]] = []
    for item in watchlist or []:
        if not isinstance(item, dict) or not item.get("ticker"):
            continue
        ticker = str(item["ticker"]).strip().upper().removesuffix(".JK")
        q = q_map.get(ticker) or {}
        idx_entry = idx_map.get(ticker) or {}

        price_raw = q.get("close") if is_num(q.get("close")) else idx_entry.get("price")
        price = float(price_raw) if is_num(price_raw) and float(price_raw) > 0 else None

        buy_below = float(item["buy_below"]) if is_num(item.get("buy_below")) and float(item["buy_below"]) > 0 else None
        sell_above = float(item["sell_above"]) if is_num(item.get("sell_above")) and float(item["sell_above"]) > 0 else None
        stop_loss = float(item["stop_loss"]) if is_num(item.get("stop_loss")) and float(item["stop_loss"]) > 0 else None

        pct_to_buy = (
            round((price - buy_below) / buy_below * 100.0, 2)
            if (price is not None and buy_below and buy_below > 0)
            else None
        )
        pct_to_sell = (
            round((sell_above - price) / price * 100.0, 2)
            if (price is not None and sell_above and price > 0)
            else None
        )
        pct_to_stop = (
            round((price - stop_loss) / price * 100.0, 2)
            if (price is not None and stop_loss and price > 0)
            else None
        )

        if price is None:
            zone = "NO QUOTE"
        elif stop_loss and price <= stop_loss:
            zone = "STOP BREACHED"
        elif buy_below and price <= buy_below:
            zone = "IN BUY ZONE"
        elif sell_above and price >= sell_above:
            zone = "ABOVE TARGET"
        else:
            zone = "NEUTRAL"

        rows.append({
            "Ticker": ticker,
            "Sector": str(item.get("sector") or q.get("sector") or "Unknown"),
            "Price": price,
            "Buy Below": buy_below,
            "Dist vs Buy %": pct_to_buy,
            "Sell Above": sell_above,
            "Upside to TP %": pct_to_sell,
            "Stop Loss": stop_loss,
            "Cushion to SL %": pct_to_stop,
            "Zone": zone,
            "Bar Date": q.get("bar_date") or idx_entry.get("as_of") or "-",
        })
    return rows


def normalize_scanner_rows(scan_payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Flatten scanner hits into clean sortable rows for the Market Overview table."""
    if not isinstance(scan_payload, dict):
        return []
    rows: list[dict[str, Any]] = []
    for h in scan_payload.get("hits") or []:
        if not isinstance(h, dict):
            continue
        rows.append({
            "Ticker": str(h.get("ticker") or ""),
            "Sector": str(h.get("sector") or "Lainnya"),
            "Close (Rp)": h.get("close"),
            "1D %": h.get("change_pct"),
            "Setups": ", ".join(h.get("setups") or []),
            "Entry Zone": h.get("entry_range") or "-",
            "Stop Loss": h.get("stop_loss"),
            "Target (TP)": h.get("target_price"),
            "R:R": h.get("risk_reward_ratio"),
            "RSI(14)": h.get("rsi"),
            "SMA20": h.get("ma20"),
            "Vol Ratio 20D": h.get("vol_ratio_20d"),
            "Turnover (Rp B)": h.get("turnover_b"),
            "Bar Date": str(h.get("bar_date") or scan_payload.get("as_of") or ""),
        })
    return rows


def prepare_ohlcv_indicators(ohlcv_records: list[dict[str, Any]] | None) -> pd.DataFrame:
    """Build OHLCV DataFrame with SMA(20,50,200), EMA(10), RSI(14), and MACD(12,26,9)."""
    if not ohlcv_records:
        return pd.DataFrame()
    df = pd.DataFrame(ohlcv_records).copy()
    if "Close" not in df.columns or df.empty:
        return pd.DataFrame()

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    else:
        df["Date"] = pd.RangeIndex(start=0, stop=len(df))

    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Close"]).reset_index(drop=True)
    if df.empty:
        return df

    if pd.api.types.is_datetime64_any_dtype(df["Date"]):
        has_time = bool(((df["Date"].dt.hour != 0) | (df["Date"].dt.minute != 0)).any())
        fmt = "%Y-%m-%d %H:%M" if has_time else "%Y-%m-%d"
        df["BarLabel"] = df["Date"].dt.strftime(fmt)
        df = df.drop_duplicates(subset=["BarLabel"], keep="last").reset_index(drop=True)
    else:
        df["BarLabel"] = df["Date"].astype(str)

    close = df["Close"].astype(float)
    df["SMA20"] = close.rolling(20, min_periods=20).mean()
    df["SMA50"] = close.rolling(50, min_periods=50).mean()
    df["SMA200"] = close.rolling(200, min_periods=200).mean()
    df["EMA10"] = close.ewm(span=10, adjust=False, min_periods=10).mean()

    delta = close.diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)
    avg_gain = gains.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    avg_loss = losses.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0.0, float("nan"))
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Where avg_loss is zero and gains exist after warmup, RSI is 100
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi.iloc[:13] = float("nan")
    df["RSI14"] = rsi

    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    df["MACD_line"] = ema12 - ema26
    df["MACD_signal"] = df["MACD_line"].ewm(span=9, adjust=False, min_periods=9).mean()
    df["MACD_hist"] = df["MACD_line"] - df["MACD_signal"]
    return df


def compute_lot_calculator(
    budget_idr: float,
    max_risk_pct: float,
    entry_price: float,
    stop_loss: float,
    target_price: float,
    current_price: float | None = None,
) -> dict[str, Any]:
    """Compute session-only IDX lot sizing using idx_quant guardrails (never persisted)."""
    cfg = RiskConfig(
        budget_idr=max(1_000_000.0, float(budget_idr)),
        max_risk_pct=max(0.1, float(max_risk_pct)),
        is_custom_budget=True,
    )
    return size_idx_position(
        entry_price=float(entry_price),
        stop_loss=float(stop_loss),
        target_price=float(target_price),
        current_price=current_price,
        config=cfg,
    )


def has_private_paper_source(secrets_map: Mapping[str, Any] | None) -> bool:
    """Return True only when a private paper-ledger source is explicitly configured in secrets."""
    if not secrets_map:
        return False
    try:
        gist_id = str(secrets_map.get("paper_gist_id") or "").strip()
        gist_tok = str(secrets_map.get("paper_gist_token") or secrets_map.get("github_pat") or "").strip()
        local_path = str(secrets_map.get("paper_ledger_path") or "").strip()
    except Exception:  # noqa: BLE001
        return False
    return bool((gist_id and gist_tok) or local_path)


def compute_paper_metrics(
    ledger: dict[str, Any],
    quotes: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Derive equity curve, open position table, win rate, and R-multiples from a paper ledger."""
    q_map = {str(k).upper(): v for k, v in (quotes or {}).items() if isinstance(v, dict)}

    def _quote_lookup(sym: str) -> dict[str, Any] | None:
        item = q_map.get(sym.strip().upper().removesuffix(".JK"))
        if not item or not is_num(item.get("close")):
            return None
        return {
            "close": float(item["close"]),
            "high": float(item.get("high") or item["close"]),
            "low": float(item.get("low") or item["close"]),
            "date": str(item.get("bar_date") or ""),
        }

    summary = evaluate_ledger_status(ledger, quote_fn=_quote_lookup)
    starting_cap = float(summary.get("starting_capital_idr") or 0.0)
    closed_trades = list(ledger.get("closed_trades") or [])

    equity_curve: list[dict[str, Any]] = [
        {"Step": 0, "Label": "Start", "Equity (IDR)": starting_cap, "Net PnL (IDR)": 0.0}
    ]
    running_equity = starting_cap
    r_multiples: list[float] = []
    for idx, tr in enumerate(closed_trades, start=1):
        pnl = float(tr.get("net_pnl_idr") or 0.0)
        running_equity += pnl
        equity_curve.append({
            "Step": idx,
            "Label": f"{tr.get('ticker', '?')} ({str(tr.get('closed_at', ''))[:10]})",
            "Equity (IDR)": round(running_equity, 0),
            "Net PnL (IDR)": round(pnl, 0),
        })
        r_val = tr.get("r_multiple")
        if is_num(r_val) and not math.isnan(float(r_val)):
            r_multiples.append(float(r_val))

    # Append live mark-to-market point as final step if open positions exist
    if summary.get("open_positions"):
        equity_curve.append({
            "Step": len(equity_curve),
            "Label": "Current MTM",
            "Equity (IDR)": round(float(summary.get("total_equity_idr") or running_equity), 0),
            "Net PnL (IDR)": round(float(summary.get("total_pnl_idr") or 0.0), 0),
        })

    return {
        **summary,
        "closed_trades": closed_trades,
        "equity_curve": equity_curve,
        "r_multiples": r_multiples,
    }


def compute_initial_viewport(
    df: pd.DataFrame,
    timeframe: str = "6M",
    vertical_pad_pct: float = 8.0,
    use_category_index: bool = False,
) -> tuple[list[Any] | None, list[float] | None]:
    """Compute TradingView-style initial (x_range, y_range) while keeping full history loaded."""
    if df is None or df.empty or "Date" not in df.columns or "Close" not in df.columns:
        return None, None

    tf_bars = {
        "5M": 90,
        "1H": 90,
        "4H": 90,
        "1D": 130,
        "1M": 22,
        "3M": 65,
        "6M": 130,
        "1Y": 252,
        "ALL": len(df),
    }
    n_bars = tf_bars.get(str(timeframe).strip().upper(), 130)
    tail = df.tail(max(1, min(n_bars, len(df))))
    if tail.empty:
        return None, None

    if use_category_index:
        start_idx = max(0, len(df) - len(tail))
        end_idx = len(df) - 1
        x_range: list[Any] = [start_idx - 0.5, end_idx + 2.5]
    else:
        x_start = tail["Date"].iloc[0]
        x_end = tail["Date"].iloc[-1]
        if pd.api.types.is_datetime64_any_dtype(df["Date"]):
            x_range = [x_start, x_end + pd.Timedelta(days=3)]
        else:
            x_range = [x_start, x_end]

    low_col = "Low" if "Low" in tail.columns and tail["Low"].notna().any() else "Close"
    high_col = "High" if "High" in tail.columns and tail["High"].notna().any() else "Close"
    low_min = float(tail[low_col].min())
    high_max = float(tail[high_col].max())
    if not (math.isfinite(low_min) and math.isfinite(high_max)):
        return x_range, None

    span = max(0.0, high_max - low_min)
    pad = max(span * (max(0.0, float(vertical_pad_pct)) / 100.0), high_max * 0.01)
    y_range = [max(0.0, low_min - pad), high_max + pad]
    return x_range, y_range


def yahoo_chart_params_for_interval(interval: str) -> tuple[str, str, int]:
    """Return (yahoo_interval, yahoo_range, default_visible_bars) for 5m / 1H / 4H / 1D."""
    key = str(interval or "1D").strip().upper()
    mapping = {
        "5M": ("5m", "5d", 90),
        "1H": ("60m", "1mo", 90),
        "4H": ("60m", "3mo", 90),
        "1D": ("1d", "2y", 130),
    }
    return mapping.get(key, ("1d", "2y", 130))


def resample_ohlcv_4h(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate 1H WIB bars into 4H IDX session candles (09:00-12:59 and 13:00-16:59 WIB)."""
    if not records:
        return []
    df = pd.DataFrame(records).copy()
    if df.empty or "Date" not in df.columns or "Close" not in df.columns:
        return []

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Date", "Close"]).sort_values("Date")
    if df.empty:
        return []

    for col in ("Open", "High", "Low"):
        if col not in df.columns:
            df[col] = df["Close"]
        else:
            df[col] = df[col].fillna(df["Close"])
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    else:
        df["Volume"] = df["Volume"].fillna(0.0)

    agg = (
        df.set_index("Date")
        .resample("4h", origin="start_day", offset="1h")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        .dropna(subset=["Close"])
    )
    out: list[dict[str, Any]] = []
    for ts, row in agg.iterrows():
        out.append({
            "Date": ts.strftime("%Y-%m-%d %H:%M"),
            "Open": float(row["Open"]),
            "High": float(row["High"]),
            "Low": float(row["Low"]),
            "Close": float(row["Close"]),
            "Volume": float(row["Volume"]),
        })
    return out


def parse_yahoo_chart_payload(
    payload: dict[str, Any] | None,
    interval: str = "1D",
) -> list[dict[str, Any]]:
    """Parse Yahoo Finance v8 /v8/finance/chart JSON payload into WIB OHLCV records, incl. live meta bar."""
    if not isinstance(payload, dict):
        return []
    results = (payload.get("chart") or {}).get("result")
    if not isinstance(results, list) or not results:
        return []

    res0 = results[0] if isinstance(results[0], dict) else {}
    meta = res0.get("meta") if isinstance(res0.get("meta"), dict) else {}
    timestamps = res0.get("timestamp") or []
    quotes = ((res0.get("indicators") or {}).get("quote") or [{}])
    q0 = quotes[0] if (isinstance(quotes, list) and quotes and isinstance(quotes[0], dict)) else {}

    opens = q0.get("open") or []
    highs = q0.get("high") or []
    lows = q0.get("low") or []
    closes = q0.get("close") or []
    volumes = q0.get("volume") or []

    key = str(interval or "1D").strip().upper()
    date_fmt = "%Y-%m-%d" if key == "1D" else "%Y-%m-%d %H:%M"

    by_date: dict[str, dict[str, Any]] = {}
    open_by_label: dict[str, float] = {}
    for idx, ts in enumerate(timestamps):
        if ts is None:
            continue
        dt_wib = datetime.fromtimestamp(int(ts), tz=WIB)
        label = dt_wib.strftime(date_fmt)
        if idx < len(opens) and is_num(opens[idx]) and float(opens[idx]) > 0:
            open_by_label[label] = float(opens[idx])

        if idx >= len(closes):
            continue
        c_raw = closes[idx]
        if not is_num(c_raw) or float(c_raw) <= 0:
            continue
        c_val = float(c_raw)
        o_val = float(opens[idx]) if idx < len(opens) and is_num(opens[idx]) and float(opens[idx]) > 0 else c_val
        h_val = float(highs[idx]) if idx < len(highs) and is_num(highs[idx]) and float(highs[idx]) > 0 else max(o_val, c_val)
        l_val = float(lows[idx]) if idx < len(lows) and is_num(lows[idx]) and float(lows[idx]) > 0 else min(o_val, c_val)
        v_val = float(volumes[idx]) if idx < len(volumes) and is_num(volumes[idx]) and float(volumes[idx]) >= 0 else 0.0

        by_date[label] = {
            "Date": label,
            "Open": o_val,
            "High": h_val,
            "Low": l_val,
            "Close": c_val,
            "Volume": v_val,
        }

    # Upsert Yahoo's in-progress session bar from `meta` (fixes null/missing latest candle during open IDX hours)
    meta_price = meta.get("regularMarketPrice")
    meta_time = meta.get("regularMarketTime")
    if is_num(meta_price) and float(meta_price) > 0 and is_num(meta_time):
        mp = float(meta_price)
        dt_meta = datetime.fromtimestamp(int(meta_time), tz=WIB)
        if key == "1D":
            meta_label = dt_meta.strftime("%Y-%m-%d")
            last_label = max(by_date.keys()) if by_date else ""
            if not last_label or meta_label >= last_label:
                existing = by_date.get(meta_label) or {}
                o_meta = existing.get("Open") or open_by_label.get(meta_label) or mp
                hi_raw = meta.get("regularMarketDayHigh")
                lo_raw = meta.get("regularMarketDayLow")
                vol_raw = meta.get("regularMarketVolume")
                h_meta = float(hi_raw) if is_num(hi_raw) and float(hi_raw) > 0 else max(o_meta, mp, float(existing.get("High") or mp))
                l_meta = float(lo_raw) if is_num(lo_raw) and float(lo_raw) > 0 else min(o_meta, mp, float(existing.get("Low") or mp))
                v_meta = float(vol_raw) if is_num(vol_raw) and float(vol_raw) >= 0 else float(existing.get("Volume") or 0.0)
                by_date[meta_label] = {
                    "Date": meta_label,
                    "Open": float(o_meta),
                    "High": max(h_meta, float(o_meta), mp),
                    "Low": min(l_meta, float(o_meta), mp),
                    "Close": mp,
                    "Volume": v_meta,
                }
        else:
            step_min = 5 if key == "5M" else 60
            bucket_dt = dt_meta.replace(minute=(dt_meta.minute // step_min) * step_min, second=0, microsecond=0)
            meta_label = bucket_dt.strftime("%Y-%m-%d %H:%M")
            last_label = max(by_date.keys()) if by_date else ""
            if not last_label or meta_label > last_label:
                o_meta = open_by_label.get(meta_label) or mp
                by_date[meta_label] = {
                    "Date": meta_label,
                    "Open": float(o_meta),
                    "High": max(float(o_meta), mp),
                    "Low": min(float(o_meta), mp),
                    "Close": mp,
                    "Volume": 0.0,
                }

    records = [by_date[k] for k in sorted(by_date.keys())]
    if key == "4H":
        return resample_ohlcv_4h(records)
    return records


def merge_ohlcv_records(
    base_records: list[dict[str, Any]] | None,
    live_records: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Overlay live OHLCV bars onto archived JSON bars by Date so 1D charts include today's session."""
    merged: dict[str, dict[str, Any]] = {}
    for rec in list(base_records or []) + list(live_records or []):
        if not isinstance(rec, dict) or not rec.get("Date") or not is_num(rec.get("Close")):
            continue
        dt_key = str(rec["Date"]).strip()
        merged[dt_key] = {**rec, "Date": dt_key}
    return [merged[k] for k in sorted(merged.keys())]


def build_tradingview_widget_html(
    ticker: str,
    interval: str = "1D",
    height: int = 700,
    theme: str = "dark",
) -> str:
    """Build self-contained HTML for the official TradingView Advanced Chart widget (IDX:<TICKER>)."""
    head = str(ticker or "").strip().upper().split(".")[0]
    clean_ticker = re.sub(r"[^A-Z0-9]", "", head) or "BBRI"
    tv_intervals = {
        "5M": "5",
        "1H": "60",
        "4H": "240",
        "1D": "D",
    }
    tv_int = tv_intervals.get(str(interval or "1D").strip().upper(), "D")
    tv_theme = "light" if str(theme or "dark").strip().lower() == "light" else "dark"
    safe_height = max(360, min(1400, int(height)))
    container_id = f"tv_idx_{clean_ticker}_{tv_int}"

    widget_cfg = {
        "width": "100%",
        "height": safe_height,
        "symbol": f"IDX:{clean_ticker}",
        "interval": tv_int,
        "timezone": "Asia/Jakarta",
        "theme": tv_theme,
        "style": "1",
        "locale": "en",
        "enable_publishing": False,
        "hide_side_toolbar": False,
        "allow_symbol_change": True,
        "save_image": True,
        "studies": ["RSI@tv-basicstudies", "MACD@tv-basicstudies"],
        "container_id": container_id,
    }
    cfg_json = json.dumps(widget_cfg)
    return (
        f'<div class="tradingview-widget-container" style="height:{safe_height}px;width:100%;">'
        f'<div id="{container_id}" style="height:{safe_height}px;width:100%;"></div>'
        f'<script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>'
        f'<script type="text/javascript">new TradingView.widget({cfg_json});</script>'
        f"</div>"
    )


def build_watchlist_rail_items(
    watchlist: list[dict[str, Any]] | None,
    quotes: dict[str, dict[str, Any]] | None = None,
    scanner_hits: list[dict[str, Any]] | None = None,
    analyzed_tickers: list[dict[str, Any]] | None = None,
    mode: str = "watchlist",
) -> list[dict[str, Any]]:
    """Build compact left-rail stock cards for Watchlist, Scanner Hits, or AI Analyzed filters."""
    q_map = {str(k).upper(): v for k, v in (quotes or {}).items() if isinstance(v, dict)}
    hit_map = {
        str(h.get("ticker", "")).upper(): h
        for h in (scanner_hits or [])
        if isinstance(h, dict) and h.get("ticker")
    }
    ana_map = {
        str(t.get("ticker", "")).upper(): t
        for t in (analyzed_tickers or [])
        if isinstance(t, dict) and t.get("ticker")
    }
    wl_map = {
        str(w.get("ticker", "")).strip().upper().removesuffix(".JK"): w
        for w in (watchlist or [])
        if isinstance(w, dict) and w.get("ticker")
    }
    dist_map = {
        row["Ticker"]: row
        for row in compute_watchlist_distances(list(wl_map.values()), quotes=q_map, index_tickers=analyzed_tickers)
    }

    mode_key = str(mode or "watchlist").strip().lower()
    if mode_key == "scanner":
        ordered_syms = [str(h.get("ticker", "")).upper() for h in (scanner_hits or []) if isinstance(h, dict) and h.get("ticker")]
    elif mode_key == "analyzed":
        ordered_syms = sorted(ana_map.keys())
    else:
        ordered_syms = list(wl_map.keys())
        if not ordered_syms:
            ordered_syms = sorted(set(ana_map.keys()) | set(hit_map.keys()))

    seen: set[str] = set()
    items: list[dict[str, Any]] = []
    for sym in ordered_syms:
        if not sym or sym in seen:
            continue
        seen.add(sym)
        q = q_map.get(sym) or {}
        h = hit_map.get(sym) or {}
        a = ana_map.get(sym) or {}
        w = wl_map.get(sym) or {}
        d = dist_map.get(sym) or {}

        price_raw = q.get("close") if is_num(q.get("close")) else (h.get("close") if is_num(h.get("close")) else a.get("price"))
        price = float(price_raw) if is_num(price_raw) and float(price_raw) > 0 else None

        chg_raw = q.get("change_pct") if is_num(q.get("change_pct")) else (h.get("change_pct") if is_num(h.get("change_pct")) else a.get("change_1d"))
        chg = float(chg_raw) if is_num(chg_raw) else None

        name = str(a.get("company_name") or w.get("name") or w.get("sector") or h.get("sector") or q.get("sector") or sym)
        sector = str(a.get("sector") or w.get("sector") or h.get("sector") or q.get("sector") or "IDX")
        setups = list(h.get("setups") or [])
        rating = str(a.get("rating") or "").upper()
        zone = str(d.get("Zone") or "")

        badge = ""
        if rating and rating != "N/A":
            badge = rating
        elif zone in {"IN BUY ZONE", "STOP BREACHED", "ABOVE TARGET"}:
            badge = zone
        elif setups:
            badge = setups[0]

        items.append({
            "ticker": sym,
            "name": name,
            "sector": sector,
            "price": price,
            "change_pct": chg,
            "setups": setups,
            "rating": rating,
            "zone": zone,
            "badge": badge,
            "is_analyzed": sym in ana_map,
            "turnover_b": h.get("turnover_b") if is_num(h.get("turnover_b")) else q.get("turnover_b"),
            "vol_ratio_20d": h.get("vol_ratio_20d") if is_num(h.get("vol_ratio_20d")) else q.get("vol_ratio_20d"),
            "rsi": h.get("rsi") if is_num(h.get("rsi")) else q.get("rsi"),
            "ma20": h.get("ma20") if is_num(h.get("ma20")) else q.get("ma20"),
        })
    return items


def compute_flow_meter_score(
    volume_flow: dict[str, Any] | None = None,
    technical: dict[str, Any] | None = None,
    quote: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a 0..100 Net Distribution <-> Net Accumulation gauge score from volume & momentum."""
    vf = volume_flow or {}
    tech = technical or {}
    q = quote or {}

    score = 50.0
    diag = str(vf.get("flow_diagnosis") or vf.get("signal") or "").lower()
    if "akumulasi" in diag or "accumulation" in diag:
        score += 22.0
    elif "distribusi" in diag or "distribution" in diag:
        score -= 22.0

    chg_raw = tech.get("change_1d") if is_num(tech.get("change_1d")) else q.get("change_pct")
    vol_raw = vf.get("vol_ratio_20d") if is_num(vf.get("vol_ratio_20d")) else q.get("vol_ratio_20d")
    vol_mult = min(2.0, max(0.5, float(vol_raw))) if is_num(vol_raw) else 1.0

    if is_num(chg_raw):
        score += max(-18.0, min(18.0, float(chg_raw) * 3.5 * vol_mult))

    price_raw = tech.get("price") if is_num(tech.get("price")) else q.get("close")
    sma20_raw = tech.get("sma_20") if is_num(tech.get("sma_20")) else q.get("ma20")
    if is_num(price_raw) and is_num(sma20_raw) and float(sma20_raw) > 0:
        score += 7.0 if float(price_raw) >= float(sma20_raw) else -7.0

    rsi_raw = tech.get("rsi_14") if is_num(tech.get("rsi_14")) else q.get("rsi")
    if is_num(rsi_raw):
        score += max(-8.0, min(8.0, (float(rsi_raw) - 50.0) * 0.35))

    clamped = round(max(4.0, min(96.0, score)), 1)
    if clamped >= 58.0:
        label = str(vf.get("flow_diagnosis") or "Net Accumulation")
        tone = "green"
    elif clamped <= 42.0:
        label = str(vf.get("flow_diagnosis") or "Net Distribution")
        tone = "red"
    else:
        label = str(vf.get("flow_diagnosis") or "Balanced / Neutral Flow")
        tone = "neutral"

    return {"score": clamped, "label": label, "tone": tone}


def build_keystats_pairs(
    technical: dict[str, Any] | None = None,
    fundamentals: dict[str, Any] | None = None,
    volume_flow: dict[str, Any] | None = None,
    plan: dict[str, Any] | None = None,
    quote: dict[str, Any] | None = None,
) -> list[tuple[str, str]]:
    """Return formatted key-value pairs for the Stockbit-style Keystats grid."""
    t = technical or {}
    f = fundamentals or {}
    v = volume_flow or {}
    p = plan or {}
    q = quote or {}

    def _rp(val: Any) -> str:
        return f"Rp {float(val):,.0f}" if is_num(val) and float(val) > 0 else "-"

    def _num(val: Any, suffix: str = "", digits: int = 2) -> str:
        return f"{float(val):.{digits}f}{suffix}" if is_num(val) else "-"

    rsi = t.get("rsi_14") if is_num(t.get("rsi_14")) else q.get("rsi")
    sma20 = t.get("sma_20") if is_num(t.get("sma_20")) else q.get("ma20")
    vol_r = v.get("vol_ratio_20d") if is_num(v.get("vol_ratio_20d")) else q.get("vol_ratio_20d")
    turn_b = q.get("turnover_b")

    low52 = _rp(t.get("low_52w"))
    high52 = _rp(t.get("high_52w"))
    range52 = f"{low52} – {high52}" if (low52 != "-" or high52 != "-") else "-"

    return [
        ("P/E Ratio (TTM)", _num(f.get("pe"), "x")),
        ("Price to Book (PBV)", _num(f.get("pbv"), "x")),
        ("Return on Equity (ROE)", _num(f.get("roe"), "%")),
        ("Debt to Equity (DER)", _num(f.get("der"), "x")),
        ("Dividend Yield", _num(f.get("div_yield"), "%")),
        ("RSI (14)", _num(rsi, "", 1)),
        ("SMA 20", _rp(sma20)),
        ("SMA 50 / SMA 200", f"{_rp(t.get('sma_50'))} / {_rp(t.get('sma_200'))}"),
        ("ATR (14) Volatility", _rp(t.get("atr_14"))),
        ("52-Week Range", range52),
        ("20D Volume Ratio", _num(vol_r, "x")),
        ("Daily Turnover", f"Rp {float(turn_b):.2f}B" if is_num(turn_b) else (str(p.get("entry_range")) if p.get("entry_range") else "-")),
    ]


def analyze_market_structure(
    df: pd.DataFrame | None,
    pivot_span: int = 3,
    max_swings: int = 18,
    max_breaks: int = 8,
    max_zones: int = 4,
) -> dict[str, Any]:
    """Detect SMC swing pivots (H/L/HH/HL/LH/LL), BOS/CHoCH breaks, unmitigated OBs, and FVGs."""
    empty_res: dict[str, Any] = {
        "available": False,
        "trend_bias": "neutral",
        "swings": [],
        "breaks": [],
        "order_blocks": [],
        "fvgs": [],
        "last_break": None,
        "protected_high": None,
        "protected_low": None,
    }
    if df is None or df.empty or "Close" not in df.columns:
        return empty_res

    span = max(2, int(pivot_span))
    n = len(df)
    if n < (2 * span + 3):
        return empty_res

    closes = [float(x) for x in df["Close"].tolist()]
    opens = [float(x) if pd.notna(x) else closes[i] for i, x in enumerate(df["Open"].tolist())] if "Open" in df.columns else list(closes)
    highs = [float(x) if pd.notna(x) else max(opens[i], closes[i]) for i, x in enumerate(df["High"].tolist())] if "High" in df.columns else list(closes)
    lows = [float(x) if pd.notna(x) else min(opens[i], closes[i]) for i, x in enumerate(df["Low"].tolist())] if "Low" in df.columns else list(closes)

    if "BarLabel" in df.columns:
        labels = [str(x) for x in df["BarLabel"].tolist()]
    elif "Date" in df.columns:
        labels = [str(x) for x in df["Date"].tolist()]
    else:
        labels = [str(i) for i in range(n)]

    ranges = [max(highs[i] - lows[i], closes[i] * 0.002) for i in range(n)]
    avg_range = max(sum(ranges) / float(n), max(closes[-1] * 0.002, 1.0))

    swings: list[dict[str, Any]] = []
    breaks: list[dict[str, Any]] = []
    raw_obs: list[dict[str, Any]] = []

    last_sh_price: float | None = None
    last_sl_price: float | None = None
    active_high: dict[str, Any] | None = None
    active_low: dict[str, Any] | None = None
    trend_bias = "neutral"

    for t in range(2 * span, n):
        p = t - span
        h_p = highs[p]
        is_sh = all(h_p >= highs[p - k] for k in range(1, span + 1)) and all(h_p > highs[p + k] for k in range(1, span + 1))
        if is_sh:
            tag = "H" if last_sh_price is None else ("HH" if h_p > last_sh_price else "LH")
            last_sh_price = h_p
            sh_obj = {
                "index": p,
                "bar_label": labels[p],
                "kind": "high",
                "tag": tag,
                "price": h_p,
                "broken": False,
            }
            swings.append(sh_obj)
            active_high = sh_obj

        l_p = lows[p]
        is_sl = all(l_p <= lows[p - k] for k in range(1, span + 1)) and all(l_p < lows[p + k] for k in range(1, span + 1))
        if is_sl:
            tag = "L" if last_sl_price is None else ("HL" if l_p > last_sl_price else "LL")
            last_sl_price = l_p
            sl_obj = {
                "index": p,
                "bar_label": labels[p],
                "kind": "low",
                "tag": tag,
                "price": l_p,
                "broken": False,
            }
            swings.append(sl_obj)
            active_low = sl_obj

        # Bullish Break of Structure / Change of Character (body close above active Swing High)
        if active_high is not None and not active_high["broken"] and closes[t] > active_high["price"]:
            brk_type = "CHoCH" if trend_bias == "bearish" else "BOS"
            active_high["broken"] = True
            trend_bias = "bullish"
            mid_idx = (int(active_high["index"]) + t) // 2
            breaks.append({
                "type": brk_type,
                "direction": "bullish",
                "label": f"{brk_type} ↑",
                "price": float(active_high["price"]),
                "from_index": int(active_high["index"]),
                "from_label": str(active_high["bar_label"]),
                "mid_index": mid_idx,
                "mid_label": labels[mid_idx],
                "to_index": t,
                "to_label": labels[t],
            })

            leg_start = max(
                0,
                int(active_low["index"]) if (active_low is not None and int(active_low["index"]) < t) else int(active_high["index"]),
            )
            bear_cands = [k for k in range(leg_start, t) if closes[k] < opens[k]]
            ob_idx = bear_cands[-1] if bear_cands else min(range(leg_start, t), key=lambda idx: lows[idx])
            ob_bot = lows[ob_idx]
            ob_top = min(highs[ob_idx], ob_bot + 2.5 * avg_range)
            if ob_top <= ob_bot:
                ob_top = ob_bot + max(avg_range * 0.25, 1.0)
            raw_obs.append({
                "kind": "bullish",
                "label": "+OB",
                "start_index": ob_idx,
                "start_label": labels[ob_idx],
                "break_index": t,
                "bottom": round(ob_bot, 2),
                "top": round(ob_top, 2),
            })

        # Bearish Break of Structure / Change of Character (body close below active Swing Low)
        if active_low is not None and not active_low["broken"] and closes[t] < active_low["price"]:
            brk_type = "CHoCH" if trend_bias == "bullish" else "BOS"
            active_low["broken"] = True
            trend_bias = "bearish"
            mid_idx = (int(active_low["index"]) + t) // 2
            breaks.append({
                "type": brk_type,
                "direction": "bearish",
                "label": f"{brk_type} ↓",
                "price": float(active_low["price"]),
                "from_index": int(active_low["index"]),
                "from_label": str(active_low["bar_label"]),
                "mid_index": mid_idx,
                "mid_label": labels[mid_idx],
                "to_index": t,
                "to_label": labels[t],
            })

            leg_start = max(
                0,
                int(active_high["index"]) if (active_high is not None and int(active_high["index"]) < t) else int(active_low["index"]),
            )
            bull_cands = [k for k in range(leg_start, t) if closes[k] > opens[k]]
            ob_idx = bull_cands[-1] if bull_cands else max(range(leg_start, t), key=lambda idx: highs[idx])
            ob_top = highs[ob_idx]
            ob_bot = max(lows[ob_idx], ob_top - 2.5 * avg_range)
            if ob_top <= ob_bot:
                ob_bot = max(0.0, ob_top - max(avg_range * 0.25, 1.0))
            raw_obs.append({
                "kind": "bearish",
                "label": "-OB",
                "start_index": ob_idx,
                "start_label": labels[ob_idx],
                "break_index": t,
                "bottom": round(ob_bot, 2),
                "top": round(ob_top, 2),
            })

    # Filter unmitigated Order Blocks (not closed through after the break bar)
    unmitigated_obs: list[dict[str, Any]] = []
    seen_ob_keys: set[tuple[str, int]] = set()
    for ob in raw_obs:
        key = (str(ob["kind"]), int(ob["start_index"]))
        if key in seen_ob_keys:
            continue
        b_idx = int(ob["break_index"])
        if ob["kind"] == "bullish":
            invalidated = any(closes[m] < float(ob["bottom"]) for m in range(b_idx + 1, n))
        else:
            invalidated = any(closes[m] > float(ob["top"]) for m in range(b_idx + 1, n))
        if not invalidated:
            seen_ob_keys.add(key)
            unmitigated_obs.append({
                "kind": ob["kind"],
                "label": ob["label"],
                "start_index": int(ob["start_index"]),
                "start_label": ob["start_label"],
                "end_index": n - 1,
                "end_label": labels[n - 1],
                "bottom": float(ob["bottom"]),
                "top": float(ob["top"]),
            })

    # Detect unmitigated 3-candle Fair Value Gaps (FVG)
    min_gap = 0.15 * avg_range
    unmitigated_fvgs: list[dict[str, Any]] = []
    for i in range(2, n):
        # Bullish FVG: Low[i] > High[i - 2]
        if lows[i] - highs[i - 2] >= min_gap:
            bot = highs[i - 2]
            top = lows[i]
            filled = any(lows[m] <= bot for m in range(i + 1, n))
            if not filled:
                unmitigated_fvgs.append({
                    "kind": "bullish",
                    "label": "+FVG",
                    "start_index": i - 2,
                    "start_label": labels[i - 2],
                    "end_index": n - 1,
                    "end_label": labels[n - 1],
                    "bottom": round(bot, 2),
                    "top": round(top, 2),
                })
        # Bearish FVG: Low[i - 2] > High[i]
        elif lows[i - 2] - highs[i] >= min_gap:
            top = lows[i - 2]
            bot = highs[i]
            filled = any(highs[m] >= top for m in range(i + 1, n))
            if not filled:
                unmitigated_fvgs.append({
                    "kind": "bearish",
                    "label": "-FVG",
                    "start_index": i - 2,
                    "start_label": labels[i - 2],
                    "end_index": n - 1,
                    "end_label": labels[n - 1],
                    "bottom": round(bot, 2),
                    "top": round(top, 2),
                })

    clean_swings = [
        {k: v for k, v in s.items() if k != "broken"}
        for s in swings
    ]
    latest_high = next((s for s in reversed(clean_swings) if s["kind"] == "high"), None)
    latest_low = next((s for s in reversed(clean_swings) if s["kind"] == "low"), None)

    if trend_bias == "neutral" and clean_swings:
        last_tag = clean_swings[-1]["tag"]
        if last_tag in {"HH", "HL"}:
            trend_bias = "bullish"
        elif last_tag in {"LL", "LH"}:
            trend_bias = "bearish"

    return {
        "available": bool(clean_swings or breaks or unmitigated_obs or unmitigated_fvgs),
        "trend_bias": trend_bias,
        "swings": clean_swings[-max(1, int(max_swings)):],
        "breaks": breaks[-max(1, int(max_breaks)):],
        "order_blocks": unmitigated_obs[-max(1, int(max_zones)):],
        "fvgs": unmitigated_fvgs[-max(1, int(max_zones)):],
        "last_break": breaks[-1] if breaks else None,
        "protected_high": latest_high,
        "protected_low": latest_low,
    }
