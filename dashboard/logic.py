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
    """Parse Yahoo Finance v8 /v8/finance/chart JSON payload into WIB OHLCV records."""
    if not isinstance(payload, dict):
        return []
    results = (payload.get("chart") or {}).get("result")
    if not isinstance(results, list) or not results:
        return []

    res0 = results[0] if isinstance(results[0], dict) else {}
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
    for idx, ts in enumerate(timestamps):
        if ts is None or idx >= len(closes):
            continue
        c_raw = closes[idx]
        if not is_num(c_raw) or float(c_raw) <= 0:
            continue
        c_val = float(c_raw)
        o_val = float(opens[idx]) if idx < len(opens) and is_num(opens[idx]) and float(opens[idx]) > 0 else c_val
        h_val = float(highs[idx]) if idx < len(highs) and is_num(highs[idx]) and float(highs[idx]) > 0 else max(o_val, c_val)
        l_val = float(lows[idx]) if idx < len(lows) and is_num(lows[idx]) and float(lows[idx]) > 0 else min(o_val, c_val)
        v_val = float(volumes[idx]) if idx < len(volumes) and is_num(volumes[idx]) and float(volumes[idx]) >= 0 else 0.0

        dt_wib = datetime.fromtimestamp(int(ts), tz=WIB)
        label = dt_wib.strftime(date_fmt)
        by_date[label] = {
            "Date": label,
            "Open": o_val,
            "High": h_val,
            "Low": l_val,
            "Close": c_val,
            "Volume": v_val,
        }

    records = list(by_date.values())
    if key == "4H":
        return resample_ohlcv_4h(records)
    return records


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


def make_drawing_storage_key(ticker: str, interval: str) -> str:
    """Return deterministic browser localStorage key for per-ticker, per-timeframe chart drawings."""
    head = str(ticker or "").strip().upper().split(".")[0]
    clean_ticker = re.sub(r"[^A-Z0-9]", "", head) or "BBRI"
    clean_int = re.sub(r"[^A-Z0-9]", "", str(interval or "1D").strip().upper()) or "1D"
    return f"idx_drawings_v1_{clean_ticker}_{clean_int}"


def build_autosave_plotly_html(
    fig_json: str,
    bar_labels: list[str],
    ticker: str,
    interval: str = "1D",
    height: int = 720,
) -> str:
    """Wrap a Plotly figure JSON in a self-contained HTML canvas with instant localStorage auto-save."""
    storage_key = make_drawing_storage_key(ticker, interval)
    safe_height = max(420, min(1400, int(height)))
    safe_fig_json = (fig_json or "{}").replace("</", "<\\/")
    safe_labels_json = json.dumps([str(x) for x in (bar_labels or [])]).replace("</", "<\\/")
    safe_key_json = json.dumps(storage_key)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  html, body {{
    margin: 0;
    padding: 0;
    background: transparent;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    overflow: hidden;
  }}
  .draw-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    padding: 4px 8px;
    border-radius: 8px;
    background: rgba(128, 128, 128, 0.12);
    border: 1px solid rgba(128, 128, 128, 0.25);
    margin-bottom: 4px;
    font-size: 12px;
  }}
  .draw-btn {{
    cursor: pointer;
    border: 1px solid rgba(128, 128, 128, 0.35);
    background: rgba(128, 128, 128, 0.14);
    color: inherit;
    border-radius: 6px;
    padding: 3px 8px;
    font-size: 12px;
    font-weight: 500;
  }}
  .draw-btn.active {{
    border-color: #3b82f6;
    background: rgba(59, 130, 246, 0.25);
    font-weight: 600;
  }}
  .swatch {{
    width: 16px;
    height: 16px;
    border-radius: 50%;
    cursor: pointer;
    border: 2px solid transparent;
    display: inline-block;
  }}
  .swatch.active {{
    border-color: #ffffff;
    box-shadow: 0 0 0 1px #3b82f6;
  }}
  .status-pill {{
    margin-left: auto;
    font-size: 11.5px;
    opacity: 0.88;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(34, 197, 94, 0.16);
    border: 1px solid rgba(34, 197, 94, 0.35);
  }}
</style>
</head>
<body>
  <div id="toolbar" class="draw-bar">
    <button class="draw-btn active" data-mode="pan" title="Pan & Scroll Zoom">Pan</button>
    <button class="draw-btn" data-mode="drawline" title="Draw Trendline / Support / Resistance">Trendline</button>
    <button class="draw-btn" data-mode="drawrect" title="Draw Supply / Demand Zone Rectangle">Zone Box</button>
    <button class="draw-btn" data-mode="drawopenpath" title="Freehand Path">Freehand</button>
    <button class="draw-btn" data-mode="drawcircle" title="Circle / Highlight">Circle</button>
    <span style="margin:0 2px;opacity:0.4;">|</span>
    <span class="swatch active" data-color="#f59e0b" style="background:#f59e0b;" title="Amber"></span>
    <span class="swatch" data-color="#22c55e" style="background:#22c55e;" title="Green"></span>
    <span class="swatch" data-color="#ef4444" style="background:#ef4444;" title="Red"></span>
    <span class="swatch" data-color="#38bdf8" style="background:#38bdf8;" title="Sky"></span>
    <span class="swatch" data-color="#a855f7" style="background:#a855f7;" title="Purple"></span>
    <span style="margin:0 2px;opacity:0.4;">|</span>
    <button id="btnUndo" class="draw-btn" title="Remove last drawing">Undo</button>
    <button id="btnClear" class="draw-btn" title="Clear all drawings on this timeframe">Clear</button>
    <span id="saveStatus" class="status-pill">Auto-save ready</span>
  </div>
  <div id="plotly_canvas" style="width:100%;height:{safe_height}px;"></div>

<script>
(function() {{
  const STORAGE_KEY = {safe_key_json};
  const BAR_LABELS = {safe_labels_json};
  const figSpec = {safe_fig_json};
  const labelToIdx = new Map(BAR_LABELS.map((lbl, idx) => [lbl, idx]));
  let activeColor = "#f59e0b";

  function detectThemeColor() {{
    try {{
      const target = (window.parent && window.parent.document)
        ? (window.parent.document.querySelector('[data-testid="stAppViewContainer"]') || window.parent.document.body)
        : null;
      if (target) {{
        const col = window.parent.getComputedStyle(target).color;
        if (col) return col;
      }}
    }} catch (e) {{}}
    return (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches)
      ? "#e2e8f0"
      : "#1e293b";
  }}

  const fgColor = detectThemeColor();
  document.body.style.color = fgColor;

  function setStatus(text, isWarn) {{
    const el = document.getElementById("saveStatus");
    if (!el) return;
    el.textContent = text;
    el.style.background = isWarn ? "rgba(239,68,68,0.18)" : "rgba(34,197,94,0.16)";
  }}

  function shiftSvgPath(pathStr, deltaX) {{
    if (!deltaX || typeof pathStr !== "string") return pathStr;
    return pathStr.replace(/([MLQCZ])\\s*([^MLQCZ]*)/gi, function(_, cmd, coords) {{
      if (!coords || !coords.trim()) return cmd;
      const nums = coords.trim().split(/[\\s,]+/).map(Number);
      const out = nums.map((val, idx) => (idx % 2 === 0 && Number.isFinite(val)) ? (val + deltaX) : val);
      return cmd + out.join(",");
    }});
  }}

  function loadStoredShapes() {{
    try {{
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) return [];
      return parsed.map(function(item) {{
        const s = Object.assign({{}}, item);
        s.editable = true;
        if (s._anchor_x0 && labelToIdx.has(s._anchor_x0)) {{
          s.x0 = labelToIdx.get(s._anchor_x0) + (typeof s._offset_x0 === "number" ? s._offset_x0 : 0);
        }}
        if (s._anchor_x1 && labelToIdx.has(s._anchor_x1)) {{
          s.x1 = labelToIdx.get(s._anchor_x1) + (typeof s._offset_x1 === "number" ? s._offset_x1 : 0);
        }}
        if (typeof s.path === "string" && s._path_ref_label && labelToIdx.has(s._path_ref_label)) {{
          const shift = labelToIdx.get(s._path_ref_label) - (typeof s._path_ref_idx === "number" ? s._path_ref_idx : 0);
          if (shift !== 0) s.path = shiftSvgPath(s.path, shift);
        }}
        delete s._anchor_x0;
        delete s._offset_x0;
        delete s._anchor_x1;
        delete s._offset_x1;
        delete s._path_ref_label;
        delete s._path_ref_idx;
        return s;
      }});
    }} catch (e) {{
      setStatus("Storage blocked by browser", true);
      return [];
    }}
  }}

  function persistCurrentShapes(gd) {{
    try {{
      const allShapes = (gd.layout && gd.layout.shapes) ? gd.layout.shapes : [];
      const userShapes = allShapes.filter(s => s && s.name !== "__system__");
      const serialized = userShapes.map(function(shape) {{
        const copy = JSON.parse(JSON.stringify(shape));
        copy.editable = true;
        if (BAR_LABELS.length > 0 && (!copy.xref || copy.xref === "x")) {{
          if (typeof copy.x0 === "number") {{
            const i0 = Math.max(0, Math.min(BAR_LABELS.length - 1, Math.round(copy.x0)));
            copy._anchor_x0 = BAR_LABELS[i0];
            copy._offset_x0 = copy.x0 - i0;
          }}
          if (typeof copy.x1 === "number") {{
            const i1 = Math.max(0, Math.min(BAR_LABELS.length - 1, Math.round(copy.x1)));
            copy._anchor_x1 = BAR_LABELS[i1];
            copy._offset_x1 = copy.x1 - i1;
          }}
          if (typeof copy.path === "string") {{
            const lastIdx = BAR_LABELS.length - 1;
            copy._path_ref_label = BAR_LABELS[lastIdx];
            copy._path_ref_idx = lastIdx;
          }}
        }}
        return copy;
      }});
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(serialized));
      setStatus("Auto-saved (" + serialized.length + " drawing" + (serialized.length === 1 ? "" : "s") + ")", false);
    }} catch (e) {{
      setStatus("Auto-save unavailable", true);
    }}
  }}

  figSpec.layout = figSpec.layout || {{}};
  figSpec.layout.font = Object.assign({{}}, figSpec.layout.font || {{}}, {{ color: fgColor }});
  figSpec.layout.newshape = {{
    line: {{ color: activeColor, width: 2 }},
    fillcolor: "rgba(245, 158, 11, 0.14)"
  }};

  const systemShapes = (figSpec.layout.shapes || []).map(function(s) {{
    return Object.assign({{}}, s, {{ name: "__system__", editable: false }});
  }});
  const restoredShapes = loadStoredShapes();
  figSpec.layout.shapes = systemShapes.concat(restoredShapes);

  const config = {{
    scrollZoom: true,
    displaylogo: false,
    responsive: true,
    doubleClick: "reset",
    edits: {{ shapePosition: true }},
    modeBarButtonsToAdd: ["drawline", "drawopenpath", "drawrect", "drawcircle", "eraseshape"],
    modeBarButtonsToRemove: ["lasso2d", "select2d"]
  }};

  const gd = document.getElementById("plotly_canvas");
  Plotly.newPlot(gd, figSpec.data || [], figSpec.layout, config).then(function() {{
    setStatus("Auto-save ON (" + restoredShapes.length + " saved)", false);

    gd.on("plotly_relayout", function(ev) {{
      if (!ev) return;
      const keys = Object.keys(ev);
      const touchedShapes = keys.some(k => k === "shapes" || k.indexOf("shapes[") === 0);
      if (touchedShapes) {{
        persistCurrentShapes(gd);
      }}
    }});
  }});

  document.querySelectorAll(".draw-btn[data-mode]").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      const mode = btn.getAttribute("data-mode");
      document.querySelectorAll(".draw-btn[data-mode]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      Plotly.relayout(gd, {{ dragmode: mode }});
    }});
  }});

  document.querySelectorAll(".swatch").forEach(function(sw) {{
    sw.addEventListener("click", function() {{
      activeColor = sw.getAttribute("data-color") || "#f59e0b";
      document.querySelectorAll(".swatch").forEach(s => s.classList.remove("active"));
      sw.classList.add("active");
      Plotly.relayout(gd, {{
        "newshape.line.color": activeColor,
        "newshape.fillcolor": activeColor + "24"
      }});
    }});
  }});

  document.getElementById("btnUndo").addEventListener("click", function() {{
    const cur = (gd.layout && gd.layout.shapes) ? gd.layout.shapes.slice() : [];
    for (let i = cur.length - 1; i >= 0; i--) {{
      if (cur[i] && cur[i].name !== "__system__") {{
        cur.splice(i, 1);
        Plotly.relayout(gd, {{ shapes: cur }});
        return;
      }}
    }}
  }});

  document.getElementById("btnClear").addEventListener("click", function() {{
    const sysOnly = ((gd.layout && gd.layout.shapes) || []).filter(s => s && s.name === "__system__");
    Plotly.relayout(gd, {{ shapes: sysOnly }});
  }});
}})();
</script>
</body>
</html>"""
