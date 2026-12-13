"""Read-only Streamlit MVP Dashboard for IDX Stock Intelligence."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dashboard.logic import (  # noqa: E402
    INTERVAL_OPTIONS,
    build_autosave_plotly_html,
    build_raw_data_url,
    build_tradingview_widget_html,
    compute_initial_viewport,
    compute_lot_calculator,
    compute_paper_metrics,
    compute_watchlist_distances,
    has_private_paper_source,
    normalize_scanner_rows,
    parse_yahoo_chart_payload,
    prepare_ohlcv_indicators,
    verify_password,
    yahoo_chart_params_for_interval,
)
from export_state import _load_watchlist_safe  # noqa: E402
from paper_ledger import load_ledger  # noqa: E402

TRADINGVIEW_CHART_CONFIG = {
    "scrollZoom": True,
    "displaylogo": False,
    "doubleClick": "reset",
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

st.set_page_config(
    page_title="IDX Stock Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="auto",
)

FOOTER_TEXT = (
    "Not financial advice. Market data comes from unofficial, delayed Yahoo Finance feeds — "
    "always verify live bid/offer quotes with your broker before placing orders."
)


def _secret_str(key: str, default: str = "") -> str:
    try:
        val = st.secrets.get(key, default)
        return str(val).strip() if val is not None else default
    except Exception:  # noqa: BLE001
        return default


def _require_auth() -> None:
    expected = _secret_str("dashboard_password")
    if not expected:
        st.error(
            "Dashboard is locked: `dashboard_password` is missing in Streamlit Secrets. "
            "Configure `dashboard_password` and `data_base_url` in `.streamlit/secrets.toml` or App Secrets."
        )
        st.stop()

    if st.session_state.get("authenticated"):
        return

    st.title("🔐 IDX Stock Intelligence")
    st.caption("Read-only analytical companion backed by the repository `data` branch.")
    with st.form("login_form", clear_on_submit=False):
        pw = st.text_input("Dashboard Password", type="password", autocomplete="current-password")
        submitted = st.form_submit_button("Sign In", use_container_width=True)
    if submitted:
        if verify_password(pw, expected):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Invalid password.")
    st.divider()
    st.caption(FOOTER_TEXT)
    st.stop()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_json_doc(relative_path: str, base_url: str, local_dir: str = "") -> dict[str, Any] | None:
    if base_url:
        try:
            url = build_raw_data_url(base_url, relative_path)
            resp = requests.get(url, timeout=12)
            if resp.status_code == 200:
                return resp.json()
        except Exception:  # noqa: BLE001
            pass

    if local_dir:
        base_path = Path(local_dir)
        if not base_path.is_absolute():
            base_path = (Path(__file__).resolve().parent / base_path).resolve()
        candidate = (base_path / relative_path).resolve()
        try:
            candidate.relative_to(base_path)
        except ValueError:
            return None
        if candidate.exists() and candidate.is_file():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                return None
    return None


@st.cache_data(ttl=90, show_spinner=False)
def fetch_yahoo_ohlcv(ticker: str, interval: str) -> list[dict[str, Any]]:
    """Fetch delayed intraday/daily OHLCV bars from Yahoo Finance v8 chart API (90s cache)."""
    sym = str(ticker or "").strip().upper().removesuffix(".JK")
    if not sym:
        return []
    yf_interval, yf_range, _ = yahoo_chart_params_for_interval(interval)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        )
    }
    params = {"interval": yf_interval, "range": yf_range, "includePrePost": "false"}
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        try:
            resp = requests.get(
                f"https://{host}/v8/finance/chart/{sym}.JK",
                headers=headers,
                params=params,
                timeout=12,
            )
            if resp.status_code == 200:
                rows = parse_yahoo_chart_payload(resp.json(), interval=interval)
                if rows:
                    return rows
        except Exception:  # noqa: BLE001
            continue
    return []


@st.cache_data(ttl=300, show_spinner=False)
def fetch_private_ledger(gist_id: str, gist_token: str, local_path: str) -> dict[str, Any] | None:
    path_obj = Path(local_path).expanduser() if local_path else ROOT_DIR / "paper_trades.json"
    if local_path and not path_obj.is_absolute():
        path_obj = (Path(__file__).resolve().parent / path_obj).resolve()
    try:
        return load_ledger(local_path=path_obj, gist_id=gist_id, gist_token=gist_token)
    except Exception:  # noqa: BLE001
        return None


def _apply_transparent_theme(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=12, r=12, t=36, b=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.18)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.18)")
    return fig


def _fmt_idr(val: Any) -> str:
    try:
        if val is None or pd.isna(val):
            return "N/A"
        return f"Rp {float(val):,.0f}"
    except Exception:  # noqa: BLE001
        return "N/A"


def _render_badge(label: str, tone: str) -> None:
    colors = {
        "green": ("#15803d", "rgba(34,197,94,0.16)"),
        "red": ("#b91c1c", "rgba(239,68,68,0.16)"),
        "amber": ("#b45309", "rgba(245,158,11,0.18)"),
        "blue": ("#1d4ed8", "rgba(59,130,246,0.16)"),
        "neutral": ("inherit", "rgba(128,128,128,0.16)"),
    }
    fg, bg = colors.get(tone, colors["neutral"])
    st.markdown(
        f'<span style="display:inline-block;padding:0.25rem 0.65rem;border-radius:999px;'
        f'font-weight:600;font-size:0.85rem;color:{fg};background:{bg};border:1px solid rgba(128,128,128,0.28);">'
        f"{label}</span>",
        unsafe_allow_html=True,
    )


def _render_market_overview(base_url: str, local_dir: str, index_doc: dict[str, Any] | None) -> None:
    st.header("Market Overview")
    scanner_doc = fetch_json_doc("scanner/latest.json", base_url, local_dir)
    brief_doc = fetch_json_doc("morning_brief/latest.json", base_url, local_dir)

    if brief_doc and isinstance(brief_doc.get("macro"), dict):
        st.subheader(f"Macro Snapshot ({brief_doc.get('as_of', '-')})")
        macro = brief_doc["macro"]
        cols = st.columns(min(4, max(1, len(macro))))
        for col, (label, item) in zip(cols, list(macro.items())[:4]):
            close = item.get("close") if isinstance(item, dict) else None
            chg = item.get("change_pct") if isinstance(item, dict) else None
            val_str = f"{close:,.2f}" if isinstance(close, (int, float)) else "N/A"
            delta_str = f"{chg:+.2f}%" if isinstance(chg, (int, float)) else None
            col.metric(label, val_str, delta=delta_str)
        if brief_doc.get("brief_text"):
            with st.expander("Latest Morning Brief (Telegram Digest)", expanded=False):
                st.markdown(brief_doc["brief_text"])

    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        st.subheader("IDX80 / LQ45 Scanner Hits")
        if scanner_doc:
            st.caption(
                f"Universe: **{scanner_doc.get('universe', 'IDX80')}** | "
                f"Bar date: **{scanner_doc.get('as_of', '-')}** | "
                f"Hits: **{scanner_doc.get('hit_count', 0)}** / {scanner_doc.get('usable', 0)} liquid names"
            )
            rows = normalize_scanner_rows(scanner_doc)
            if rows:
                df_scan = pd.DataFrame(rows)
                all_setups = sorted({
                    s.strip()
                    for item in df_scan["Setups"].tolist()
                    for s in str(item).split(",")
                    if s.strip()
                })
                chosen_setup = st.multiselect("Filter setup", options=all_setups, default=[])
                if chosen_setup:
                    mask = df_scan["Setups"].apply(lambda x: any(sel in str(x) for sel in chosen_setup))
                    df_scan = df_scan[mask]
                st.dataframe(df_scan, use_container_width=True, hide_index=True)
            else:
                st.info("No setups triggered in the latest scanner run.")
        else:
            st.info("Scanner JSON (`scanner/latest.json`) is not published on the `data` branch yet.")

    with col_right:
        st.subheader("Sector Liquidity Heatmap (5D vs 20D Flow)")
        flows = (brief_doc or {}).get("sector_flows") or {}
        if isinstance(flows, dict) and flows:
            sorted_items = sorted(flows.items(), key=lambda kv: float(kv[1]), reverse=True)
            sectors = [k for k, _ in sorted_items]
            vals = [round(float(v), 2) for _, v in sorted_items]
            fig_hm = go.Figure(
                data=go.Heatmap(
                    z=[[v] for v in vals],
                    x=["Liquidity Flow %"],
                    y=sectors,
                    colorscale="RdYlGn",
                    zmid=0.0,
                    text=[[f"{v:+.2f}%"] for v in vals],
                    texttemplate="%{text}",
                    hovertemplate="%{y}: %{z:+.2f}%<extra></extra>",
                    showscale=True,
                )
            )
            fig_hm.update_yaxes(autorange="reversed")
            _apply_transparent_theme(fig_hm, height=max(260, 48 * len(sectors) + 70))
            st.plotly_chart(fig_hm, use_container_width=True)
        else:
            st.info("Sector liquidity flow will appear after the first `morning_brief` export.")

    st.subheader("Watchlist Threshold Distances")
    watchlist = (index_doc or {}).get("watchlist") or _load_watchlist_safe(ROOT_DIR / "watchlist.json")
    quotes = (scanner_doc or {}).get("quotes") or {}
    idx_tickers = (index_doc or {}).get("tickers") or []
    wl_rows = compute_watchlist_distances(watchlist, quotes=quotes, index_tickers=idx_tickers)
    if wl_rows:
        st.dataframe(pd.DataFrame(wl_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No watchlist entries found in `index.json` yet.")


def _render_ticker_analysis(base_url: str, local_dir: str, index_doc: dict[str, Any] | None) -> None:
    st.header("Ticker Deep Analysis")
    tickers_meta = (index_doc or {}).get("tickers") or []
    analyzed_tickers = sorted({str(t.get("ticker", "")).upper() for t in tickers_meta if t.get("ticker")})

    watchlist_items = (index_doc or {}).get("watchlist") or _load_watchlist_safe(ROOT_DIR / "watchlist.json")
    wl_by_ticker = {str(w.get("ticker", "")).upper(): w for w in watchlist_items if isinstance(w, dict) and w.get("ticker")}

    scanner_doc = fetch_json_doc("scanner/latest.json", base_url, local_dir)
    scanner_hits = (scanner_doc or {}).get("hits") or []
    scanner_quotes = (scanner_doc or {}).get("quotes") or {}
    extra_tickers = sorted(
        (set(wl_by_ticker.keys()) | {str(h.get("ticker", "")).upper() for h in scanner_hits if h.get("ticker")})
        - set(analyzed_tickers)
    )
    available_tickers = analyzed_tickers + extra_tickers
    if not available_tickers:
        available_tickers = ["BBRI", "BBCA", "BMRI", "TLKM", "ASII", "ANTM"]

    qp_ticker = str(st.query_params.get("ticker") or "").strip().upper().removesuffix(".JK")
    if qp_ticker and qp_ticker not in available_tickers:
        available_tickers = [qp_ticker] + available_tickers
    default_idx = available_tickers.index(qp_ticker) if qp_ticker in available_tickers else 0

    sel_col, custom_col = st.columns([3, 2], gap="medium")
    with sel_col:
        chosen = st.selectbox(
            "Select IDX Ticker (★ = AI Deep Analysis Exported)",
            options=available_tickers,
            index=default_idx,
            format_func=lambda sym: f"{sym} ★" if sym in analyzed_tickers else sym,
        )
    with custom_col:
        custom_sym = st.text_input("Or type any IDX ticker", value="", placeholder="e.g. BBCA, BREN, GOTO").strip().upper().removesuffix(".JK")

    selected = custom_sym if custom_sym else chosen
    st.query_params["ticker"] = selected

    doc = fetch_json_doc(f"analyses/{selected}/latest.json", base_url, local_dir)
    wl_entry = wl_by_ticker.get(selected) or {}
    scan_quote = scanner_quotes.get(selected) if isinstance(scanner_quotes, dict) else None

    tech = (doc or {}).get("technical") or {}
    fund = (doc or {}).get("fundamentals") or {}
    plan = (doc or {}).get("trader_plan") or {}
    risk = (doc or {}).get("risk_check") or {}
    tm = (doc or {}).get("time_machine") or {}
    hist = (doc or {}).get("history_backtest") or {}
    dec = (doc or {}).get("portfolio_decision") or {}
    vflow = (doc or {}).get("volume_flow") or {}

    if doc:
        st.subheader(f"{selected} — {doc.get('company_name', selected)}")
        st.caption(
            f"Sector: **{doc.get('sector', 'Unknown')}** | Bar date: **{doc.get('as_of', '-')}** | "
            f"{doc.get('quote_freshness', '')}"
        )

        rating = str(dec.get("rating") or "N/A").upper()
        verdict = str(risk.get("verdict") or "N/A").upper()
        rating_tone = "green" if rating in {"BUY", "OVERWEIGHT"} else ("red" if rating in {"SELL", "UNDERWEIGHT"} else "amber")
        verdict_tone = "green" if verdict == "PASS" else ("red" if verdict == "BLOCK" else "neutral")

        b1, b2, _ = st.columns([1, 1, 4])
        with b1:
            _render_badge(f"Rating: {rating}", rating_tone)
        with b2:
            _render_badge(f"Risk Gate: {verdict}", verdict_tone)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Last Close", _fmt_idr(tech.get("price")), delta=f"{tech['change_1d']:+.2f}% 1D" if isinstance(tech.get("change_1d"), (int, float)) else None)
        m2.metric("RSI(14)", f"{tech['rsi_14']:.1f}" if isinstance(tech.get("rsi_14"), (int, float)) else "N/A")
        m3.metric("P/E | PBV", f"{fund.get('pe', 'N/A')}x | {fund.get('pbv', 'N/A')}x")
        m4.metric("Planned R:R", f"{plan.get('risk_reward_ratio', 'N/A')}x")

        if risk.get("reasons"):
            st.warning("Risk Gate Reasons: " + " | ".join(str(r) for r in risk["reasons"]))
        if risk.get("warnings"):
            st.info("Warnings: " + " | ".join(str(w) for w in risk["warnings"]))
    else:
        sector_hint = wl_entry.get("sector") or (scan_quote or {}).get("sector") or "IDX Equity"
        st.subheader(f"{selected}.JK — Live Chart Preview")
        st.caption(
            f"Sector: **{sector_hint}** | No exported `/analyze {selected}` snapshot on the `data` branch yet "
            f"(send `/analyze {selected}` in Telegram to unlock AI Entry/SL/TP, Bull vs Bear & Time Machine)."
        )

    # --- Reference horizontal levels (AI plan first, else Watchlist levels) ---
    if doc and plan:
        level_specs = [
            ("AI Entry", plan.get("entry_mid"), "#22c55e", "dot"),
            ("AI Stop Loss", plan.get("stop_loss"), "#ef4444", "dash"),
            ("AI Target Profit", plan.get("target_price"), "#10b981", "dash"),
        ]
    elif wl_entry:
        level_specs = [
            ("Watchlist Buy <", wl_entry.get("buy_below"), "#22c55e", "dot"),
            ("Watchlist Stop", wl_entry.get("stop_loss"), "#ef4444", "dash"),
            ("Watchlist Sell >", wl_entry.get("sell_above"), "#10b981", "dash"),
        ]
    else:
        level_specs = []

    # --- Multi-Timeframe Chart Toolbar (5m / 1H / 4H / 1D + Plotly vs TradingView) ---
    tb1, tb2, tb3, tb4 = st.columns([2.2, 1.8, 1.3, 1.5], gap="medium")
    with tb1:
        chart_engine = st.radio(
            "Chart Engine",
            options=["Plotly (Auto-Save Drawings + AI Levels)", "TradingView Embed"],
            index=0,
            horizontal=True,
        )
    with tb2:
        candle_tf = st.radio(
            "Candle Timeframe",
            options=list(INTERVAL_OPTIONS),
            index=3,
            horizontal=True,
        )
    with tb3:
        chart_height = st.slider("Chart Height (px)", min_value=480, max_value=1100, value=720, step=40)
    with tb4:
        if chart_engine.startswith("Plotly"):
            vertical_pad_pct = st.slider(
                "Candle Y-Pad %",
                min_value=2,
                max_value=45,
                value=8,
                step=1,
                help="Smaller % = taller/stretched candles; larger % = shorter/compressed candles.",
            )
            tv_theme = "Dark"
        else:
            tv_theme = st.radio("TradingView Theme", options=["Dark", "Light"], index=0, horizontal=True)
            vertical_pad_pct = 8

    latest_candle_close: float | None = None

    if chart_engine.startswith("Plotly"):
        if candle_tf == "1D" and doc and doc.get("ohlcv_records"):
            raw_records = doc["ohlcv_records"]
            source_label = "Exported 1D snapshot (`data` branch)"
        else:
            raw_records = fetch_yahoo_ohlcv(selected, candle_tf)
            if not raw_records and candle_tf == "1D" and doc and doc.get("ohlcv_records"):
                raw_records = doc["ohlcv_records"]
                source_label = "Exported 1D snapshot (`data` branch)"
            else:
                source_label = f"Delayed Yahoo Finance `{candle_tf}` feed (WIB, 90s cache)"

        df_ind = prepare_ohlcv_indicators(raw_records)
        if not df_ind.empty:
            df_plot = df_ind.tail(520).reset_index(drop=True)
            latest_candle_close = float(df_plot["Close"].iloc[-1])
            st.caption(
                f"Source: {source_label} ({len(df_plot)} `{candle_tf}` bars) | "
                "Drawings save automatically to your browser per ticker & timeframe — no Save button needed."
            )

            x_vals = df_plot["BarLabel"]
            x_range, y_range = compute_initial_viewport(
                df_plot,
                timeframe=candle_tf,
                vertical_pad_pct=float(vertical_pad_pct),
                use_category_index=True,
            )
            fig = make_subplots(
                rows=3,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.04,
                row_heights=[0.58, 0.21, 0.21],
                subplot_titles=(f"{selected} ({candle_tf}) & Moving Averages", "RSI (14)", "MACD (12, 26, 9)"),
            )
            fig.add_trace(
                go.Candlestick(
                    x=x_vals,
                    open=df_plot["Open"],
                    high=df_plot["High"],
                    low=df_plot["Low"],
                    close=df_plot["Close"],
                    name=f"OHLC ({candle_tf})",
                ),
                row=1,
                col=1,
            )
            for col_name, color in (("SMA20", "#3b82f6"), ("SMA50", "#f59e0b"), ("SMA200", "#a855f7"), ("EMA10", "#06b6d4")):
                if col_name in df_plot.columns and df_plot[col_name].notna().any():
                    fig.add_trace(
                        go.Scatter(x=x_vals, y=df_plot[col_name], mode="lines", name=col_name, line=dict(width=1.4, color=color)),
                        row=1,
                        col=1,
                    )

            for label, lvl, color, dash in level_specs:
                if isinstance(lvl, (int, float)) and float(lvl) > 0:
                    fig.add_hline(
                        y=float(lvl),
                        line_color=color,
                        line_dash=dash,
                        annotation_text=f"{label}: Rp {float(lvl):,.0f}",
                        row=1,
                        col=1,
                    )

            if df_plot["RSI14"].notna().any():
                fig.add_trace(go.Scatter(x=x_vals, y=df_plot["RSI14"], name="RSI(14)", line=dict(color="#6366f1", width=1.6)), row=2, col=1)
                fig.add_hline(y=70, line_dash="dot", line_color="rgba(239,68,68,0.6)", row=2, col=1)
                fig.add_hline(y=30, line_dash="dot", line_color="rgba(34,197,94,0.6)", row=2, col=1)

            if df_plot["MACD_line"].notna().any():
                hist_colors = ["#22c55e" if (v or 0) >= 0 else "#ef4444" for v in df_plot["MACD_hist"].fillna(0)]
                fig.add_trace(go.Bar(x=x_vals, y=df_plot["MACD_hist"], name="Histogram", marker_color=hist_colors), row=3, col=1)
                fig.add_trace(go.Scatter(x=x_vals, y=df_plot["MACD_line"], name="MACD", line=dict(color="#3b82f6", width=1.4)), row=3, col=1)
                fig.add_trace(go.Scatter(x=x_vals, y=df_plot["MACD_signal"], name="Signal", line=dict(color="#f97316", width=1.4)), row=3, col=1)

            _apply_transparent_theme(fig, height=chart_height)
            fig.update_layout(
                xaxis_rangeslider_visible=False,
                dragmode="pan",
                spikedistance=-1,
            )
            fig.update_xaxes(
                type="category",
                nticks=10,
                showspikes=True,
                spikemode="across",
                spikesnap="cursor",
                spikedash="dot",
                spikethickness=1,
                spikecolor="rgba(148,163,184,0.65)",
            )
            if x_range is not None:
                fig.update_xaxes(range=x_range)

            fig.update_yaxes(side="right", fixedrange=False, range=y_range, row=1, col=1)
            fig.update_yaxes(side="right", fixedrange=True, row=2, col=1)
            fig.update_yaxes(side="right", fixedrange=True, row=3, col=1)

            plotly_html = build_autosave_plotly_html(
                fig_json=fig.to_json(),
                bar_labels=df_plot["BarLabel"].astype(str).tolist(),
                ticker=selected,
                interval=candle_tf,
                height=chart_height,
            )
            components.html(plotly_html, height=chart_height + 46, scrolling=False)
        else:
            st.warning(
                f"No `{candle_tf}` candles returned for `{selected}.JK` right now. "
                "Switch to **TradingView Embed** or try `1D`."
            )
    else:
        st.info(
            "TradingView's free embedded widget runs in a cross-origin `tradingview.com` iframe that disables "
            "saving drawings inside external apps. For **automatic zero-click drawing persistence**, use "
            "**Plotly (Auto-Save Drawings + AI Levels)**, or "
            f"[open `IDX:{selected}` directly on TradingView.com ↗](https://www.tradingview.com/chart/?symbol=IDX%3A{selected}) "
            "to auto-save in your TradingView account."
        )
        valid_lvls = [f"**{lbl}:** Rp {float(v):,.0f}" for lbl, v, _, _ in level_specs if isinstance(v, (int, float)) and float(v) > 0]
        if valid_lvls:
            st.caption("Reference levels for manual TradingView drawing: " + "  |  ".join(valid_lvls))
        tv_html = build_tradingview_widget_html(
            selected,
            interval=candle_tf,
            height=chart_height,
            theme=tv_theme.lower(),
        )
        components.html(tv_html, height=chart_height + 16, scrolling=False)

    # --- Time Machine & Session Lot Calculator ---
    tm_col, calc_col = st.columns(2, gap="large")
    with tm_col:
        st.subheader("IDX Swing Time Machine (10,000x Bootstrap)")
        if doc and tm.get("available"):
            c1, c2, c3 = st.columns(3)
            c1.metric("Hit Target First", f"{tm.get('p_target', 0) * 100:.1f}%")
            c2.metric("Hit Stop First", f"{tm.get('p_stop', 0) * 100:.1f}%")
            c3.metric("Neither (Horizon)", f"{tm.get('p_neither', 0) * 100:.1f}%")
            st.caption(f"Avg R: **{tm.get('avg_r', 0):+.3f}R** | Verdict: **{tm.get('verdict', 'N/A')}**")
        elif doc:
            st.info(tm.get("reason", "Time Machine simulation unavailable."))
        else:
            st.info(f"Run `/analyze {selected}` in Telegram to compute 10,000x Monte Carlo swing probabilities & 2Y setup backtests.")

        if doc and hist.get("available") and isinstance(hist.get("setups"), dict):
            st.markdown("**2Y Historical Setup Replay**")
            bt_rows = [
                {
                    "Setup": name,
                    "Triggered": stats.get("triggered", 0),
                    "Win Rate %": stats.get("win_rate_pct", 0),
                    "Avg Return %": stats.get("avg_ret_pct", 0),
                }
                for name, stats in hist["setups"].items()
            ]
            if bt_rows:
                st.dataframe(pd.DataFrame(bt_rows), use_container_width=True, hide_index=True)

    with calc_col:
        st.subheader("Session Lot-Size Calculator")
        st.caption("Computed in your browser session only — never saved or published.")
        budget_jt = st.slider("Portfolio Capital (Million IDR)", min_value=5, max_value=500, value=50, step=5)
        max_risk_pct = st.slider("Max Risk per Trade (%)", min_value=0.25, max_value=3.0, value=1.0, step=0.25)

        ref_spot = float(
            tech.get("price")
            or (scan_quote or {}).get("close")
            or latest_candle_close
            or 1000.0
        )
        wl_buy = float(wl_entry["buy_below"]) if isinstance(wl_entry.get("buy_below"), (int, float)) and float(wl_entry["buy_below"]) > 0 else None
        wl_sl = float(wl_entry["stop_loss"]) if isinstance(wl_entry.get("stop_loss"), (int, float)) and float(wl_entry["stop_loss"]) > 0 else None
        wl_tp = float(wl_entry["sell_above"]) if isinstance(wl_entry.get("sell_above"), (int, float)) and float(wl_entry["sell_above"]) > 0 else None

        default_entry = float(plan.get("entry_mid") or wl_buy or ref_spot)
        default_sl = float(plan.get("stop_loss") or wl_sl or max(50.0, default_entry * 0.95))
        default_tp = float(plan.get("target_price") or wl_tp or default_entry * 1.10)

        p1, p2, p3 = st.columns(3)
        entry_val = p1.number_input("Entry (Rp)", min_value=1.0, value=default_entry, step=10.0)
        sl_val = p2.number_input("Stop Loss (Rp)", min_value=1.0, value=default_sl, step=10.0)
        tp_val = p3.number_input("Target (Rp)", min_value=1.0, value=default_tp, step=10.0)

        calc = compute_lot_calculator(
            budget_idr=budget_jt * 1_000_000.0,
            max_risk_pct=max_risk_pct,
            entry_price=entry_val,
            stop_loss=sl_val,
            target_price=tp_val,
            current_price=tech.get("price") or (scan_quote or {}).get("close") or latest_candle_close,
        )
        r1, r2, r3 = st.columns(3)
        r1.metric("Recommended Lots", f"{calc['lots']} Lot ({calc['shares']:,} sh)")
        r2.metric("Order Value", _fmt_idr(calc["order_value_idr"]))
        r3.metric("Max Risk (incl. fees)", _fmt_idr(calc["max_loss_idr"]))
        st.caption(
            f"Gatekeeper: **{calc['verdict']}** | Live R:R **{calc['live_rr']}x** | "
            f"Limiting factor: `{calc['limiting_factor']}`"
        )

    if doc:
        # --- Bull vs Bear Thesis & Strategic Summary ---
        st.subheader("Research Debate: Bull vs Bear")
        if dec.get("strategic_summary"):
            st.info(f"**Portfolio Manager Summary:** {dec['strategic_summary']}")
        bull_col, bear_col = st.columns(2, gap="large")
        with bull_col:
            st.markdown("#### 🐂 Bull Thesis")
            st.write(doc.get("bull_thesis") or "-")
        with bear_col:
            st.markdown("#### 🐻 Bear Thesis")
            st.write(doc.get("bear_thesis") or "-")

        with st.expander("Volume Flow & Fundamentals Detail", expanded=False):
            st.json({"fundamentals": fund, "volume_flow": vflow, "trader_plan": plan, "portfolio_decision": dec})

        # --- Tagged News ---
        st.subheader("Tagged News & Catalysts")
        news_items = doc.get("news") or []
        if news_items:
            for item in news_items:
                tags = item.get("tags") or []
                tag_prefix = " ".join(f"`[{t}]`" for t in tags)
                title = item.get("title") or "Untitled"
                source = item.get("source") or "News"
                link = item.get("link") or ""
                if link:
                    st.markdown(f"- {tag_prefix} [{title}]({link}) — *{source}*")
                else:
                    st.markdown(f"- {tag_prefix} {title} — *{source}*")
        else:
            st.info("No recent headlines captured for this ticker.")


def _render_paper_ledger(base_url: str, local_dir: str) -> None:
    st.header("Paper Trading Ledger (Private)")
    gist_id = _secret_str("paper_gist_id")
    gist_tok = _secret_str("paper_gist_token") or _secret_str("github_pat")
    local_path = _secret_str("paper_ledger_path")

    ledger = fetch_private_ledger(gist_id, gist_tok, local_path)
    if not ledger:
        st.warning("Unable to load private paper ledger from the configured secret source.")
        return

    scanner_doc = fetch_json_doc("scanner/latest.json", base_url, local_dir)
    quotes = (scanner_doc or {}).get("quotes") or {}
    metrics = compute_paper_metrics(ledger, quotes=quotes)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Equity", _fmt_idr(metrics["total_equity_idr"]))
    k2.metric("Total Net PnL", _fmt_idr(metrics["total_pnl_idr"]), delta=f"{metrics['total_pnl_pct']:+.2f}%")
    k3.metric("Win Rate", f"{metrics['win_rate_pct']:.1f}%" if metrics["win_rate_pct"] is not None else "N/A")
    k4.metric("Avg R-Multiple", f"{metrics['avg_r']:+.2f}R" if metrics["avg_r"] is not None else "N/A")

    eq_df = pd.DataFrame(metrics["equity_curve"])
    if not eq_df.empty:
        fig_eq = go.Figure(
            go.Scatter(
                x=eq_df["Label"],
                y=eq_df["Equity (IDR)"],
                mode="lines+markers",
                fill="tozeroy",
                name="Equity",
            )
        )
        fig_eq.update_layout(title="Equity Curve (Realized + Mark-to-Market)", dragmode="pan")
        _apply_transparent_theme(fig_eq, height=340)
        st.plotly_chart(fig_eq, use_container_width=True, config=TRADINGVIEW_CHART_CONFIG)

    c_open, c_hist = st.columns(2, gap="large")
    with c_open:
        st.subheader("Open Positions")
        if metrics["open_positions"]:
            st.dataframe(pd.DataFrame(metrics["open_positions"]), use_container_width=True, hide_index=True)
        else:
            st.info("No open paper positions.")

    with c_hist:
        st.subheader("R-Multiple Distribution")
        r_vals = metrics["r_multiples"]
        if r_vals:
            fig_r = go.Figure(go.Histogram(x=r_vals, nbinsx=10, name="R-Multiple"))
            fig_r.add_vline(x=0.0, line_dash="dash", line_color="rgba(128,128,128,0.8)")
            _apply_transparent_theme(fig_r, height=320)
            st.plotly_chart(fig_r, use_container_width=True)
        else:
            st.info("Close at least one trade with a Stop Loss to plot R-multiples.")

    if metrics["closed_trades"]:
        with st.expander(f"Closed Trades ({metrics['closed_count']})", expanded=False):
            st.dataframe(pd.DataFrame(metrics["closed_trades"]), use_container_width=True, hide_index=True)


def main() -> None:
    _require_auth()

    base_url = _secret_str("data_base_url")
    local_dir = _secret_str("local_data_dir")
    index_doc = fetch_json_doc("index.json", base_url, local_dir)

    show_paper = has_private_paper_source(st.secrets)
    pages = ["Market Overview", "Ticker Analysis"] + (["Paper Ledger"] if show_paper else [])

    qp_ticker = str(st.query_params.get("ticker") or "").strip()
    default_page_idx = 1 if qp_ticker else 0

    with st.sidebar:
        st.title("📈 IDX Intelligence")
        page = st.radio("Navigation", options=pages, index=default_page_idx)
        st.divider()
        if index_doc:
            st.caption(f"Index updated: `{str(index_doc.get('exported_at', '-'))[:19]}`")
            st.caption(f"Tickers indexed: **{len(index_doc.get('tickers') or [])}**")
        if st.button("🔄 Refresh Cached Data", use_container_width=True):
            fetch_json_doc.clear()
            fetch_yahoo_ohlcv.clear()
            fetch_private_ledger.clear()
            st.rerun()
        if st.button("Sign Out", use_container_width=True):
            st.session_state["authenticated"] = False
            st.rerun()

    if page == "Market Overview":
        _render_market_overview(base_url, local_dir, index_doc)
    elif page == "Ticker Analysis":
        _render_ticker_analysis(base_url, local_dir, index_doc)
    elif page == "Paper Ledger" and show_paper:
        _render_paper_ledger(base_url, local_dir)

    st.divider()
    st.caption(FOOTER_TEXT)


if __name__ == "__main__":
    main()
