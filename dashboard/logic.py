"""Pure data, indicator, and risk-sizing helpers for the Streamlit dashboard.

Kept strictly free of `streamlit` / `plotly` imports so unit tests run offline
using only the root runtime dependencies.
"""

from __future__ import annotations

import hmac
import math
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

import pandas as pd

from idx_quant import RiskConfig, is_num, size_idx_position
from paper_ledger import evaluate_ledger_status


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
) -> tuple[list[Any] | None, list[float] | None]:
    """Compute TradingView-style initial (x_range, y_range) while keeping full history loaded."""
    if df is None or df.empty or "Date" not in df.columns or "Close" not in df.columns:
        return None, None

    tf_bars = {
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

    x_start = tail["Date"].iloc[0]
    x_end = tail["Date"].iloc[-1]
    if pd.api.types.is_datetime64_any_dtype(df["Date"]):
        x_range: list[Any] = [x_start, x_end + pd.Timedelta(days=3)]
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
