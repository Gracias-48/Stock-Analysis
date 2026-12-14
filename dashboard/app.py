"""Stockbit-inspired 3-column trading terminal UI for IDX Stock Intelligence."""

from __future__ import annotations

import html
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
    analyze_market_structure,
    build_keystats_pairs,
    build_raw_data_url,
    build_tradingview_widget_html,
    build_watchlist_rail_items,
    compute_flow_meter_score,
    compute_initial_viewport,
    compute_lot_calculator,
    compute_paper_metrics,
    compute_watchlist_distances,
    has_private_paper_source,
    merge_ohlcv_records,
    normalize_scanner_rows,
    parse_yahoo_chart_payload,
    prepare_ohlcv_indicators,
    verify_password,
    yahoo_chart_params_for_interval,
)
from export_state import _load_watchlist_safe  # noqa: E402
from paper_ledger import load_ledger  # noqa: E402

st.set_page_config(
    page_title="IDX Stock Intelligence Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TRADINGVIEW_CHART_CONFIG = {
    "scrollZoom": True,
    "displaylogo": False,
    "doubleClick": "reset",
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

FOOTER_TEXT = (
    "Not financial advice. Market data comes from unofficial, delayed Yahoo Finance feeds — "
    "always verify live bid/offer quotes with your licensed IDX broker before placing orders."
)

TERMINAL_CSS = """
<style>
  .block-container {
    padding-top: 2.6rem !important;
    padding-bottom: 1.5rem !important;
    padding-left: 1.1rem !important;
    padding-right: 1.1rem !important;
    max-width: 100% !important;
  }
  header[data-testid="stHeader"] {
    height: 1.8rem !important;
    background: transparent !important;
    pointer-events: none !important;
  }
  header[data-testid="stHeader"] button,
  header[data-testid="stHeader"] a {
    pointer-events: auto !important;
  }
  div[data-testid="stVerticalBlock"] > div {
    gap: 0.55rem;
  }

  /* Terminal Surface Cards */
  .sb-panel {
    background: var(--secondary-background-color, rgba(19, 23, 34, 0.85));
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 10px;
    padding: 0.75rem 0.9rem;
    margin-bottom: 0.55rem;
  }
  .sb-topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
    background: var(--secondary-background-color, rgba(19, 23, 34, 0.92));
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 10px;
    padding: 0.55rem 0.9rem;
    margin-bottom: 0.35rem;
  }
  .sb-brand {
    font-weight: 800;
    font-size: 0.95rem;
    letter-spacing: 0.02em;
    color: #00ba88;
    margin-right: 0.35rem;
  }
  .sb-top-sym {
    font-weight: 700;
    font-size: 0.95rem;
  }
  .sb-top-name {
    font-size: 0.82rem;
    opacity: 0.72;
    margin-right: 0.35rem;
  }

  /* Stockbit-style Outlined Tag Pills */
  .sb-tag {
    display: inline-block;
    padding: 0.12rem 0.52rem;
    border-radius: 5px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    line-height: 1.35;
    white-space: nowrap;
  }
  .sb-tag-green {
    color: #00ba88;
    background: rgba(0, 186, 136, 0.11);
    border: 1px solid rgba(0, 186, 136, 0.38);
  }
  .sb-tag-red {
    color: #f23645;
    background: rgba(242, 54, 69, 0.11);
    border: 1px solid rgba(242, 54, 69, 0.38);
  }
  .sb-tag-amber {
    color: #f59e0b;
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.38);
  }
  .sb-tag-blue {
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.11);
    border: 1px solid rgba(56, 189, 248, 0.35);
  }

  /* Hero Quote Header inside Center Panel */
  .sb-hero {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    padding: 0.65rem 0.85rem;
    background: var(--secondary-background-color, rgba(19, 23, 34, 0.75));
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 10px;
    margin-bottom: 0.45rem;
    font-variant-numeric: tabular-nums;
  }
  .sb-hero-left {
    display: flex;
    align-items: center;
    gap: 0.75rem;
  }
  .sb-avatar {
    width: 40px;
    height: 40px;
    border-radius: 50%;
    background: linear-gradient(135deg, #00ba88 0%, #0ea5e9 100%);
    color: #ffffff;
    font-weight: 800;
    font-size: 0.9rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }
  .sb-hero-title {
    font-size: 1.02rem;
    font-weight: 700;
    line-height: 1.2;
  }
  .sb-hero-sub {
    font-size: 0.8rem;
    opacity: 0.68;
    font-weight: 400;
  }
  .sb-hero-price-row {
    display: flex;
    align-items: baseline;
    gap: 0.55rem;
    margin-top: 0.15rem;
  }
  .sb-price-big {
    font-size: 1.45rem;
    font-weight: 800;
    letter-spacing: -0.01em;
  }
  .sb-chg-up { color: #00ba88; font-weight: 700; font-size: 0.88rem; }
  .sb-chg-dn { color: #f23645; font-weight: 700; font-size: 0.88rem; }
  .sb-chg-fl { opacity: 0.75; font-weight: 600; font-size: 0.88rem; }

  .sb-micro-stats {
    display: flex;
    flex-wrap: wrap;
    gap: 0.85rem;
    font-size: 0.78rem;
  }
  .sb-micro-item span {
    opacity: 0.62;
    margin-right: 0.25rem;
  }
  .sb-micro-item b {
    font-weight: 600;
  }

  /* Stockbit Right-Rail Net Dist <-> Net Acc Flow Bar */
  .sb-flow-track {
    position: relative;
    height: 8px;
    border-radius: 999px;
    background: linear-gradient(90deg, #f23645 0%, #475569 50%, #00ba88 100%);
    margin: 0.65rem 0 0.35rem 0;
  }
  .sb-flow-thumb {
    position: absolute;
    top: -4px;
    width: 16px;
    height: 16px;
    border-radius: 50%;
    background: #ffffff;
    border: 3px solid #0f172a;
    box-shadow: 0 0 6px rgba(0,0,0,0.45);
    transform: translateX(-50%);
  }
  .sb-flow-labels {
    display: flex;
    justify-content: space-between;
    font-size: 0.72rem;
    opacity: 0.72;
  }

  /* Time Machine Stacked Bar */
  .sb-tm-bar {
    display: flex;
    height: 10px;
    border-radius: 999px;
    overflow: hidden;
    margin: 0.45rem 0;
    background: rgba(148, 163, 184, 0.18);
  }

  /* Keystats Grid */
  .sb-ks-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(165px, 1fr));
    gap: 0.5rem;
    margin-top: 0.35rem;
    font-variant-numeric: tabular-nums;
  }
  .sb-ks-cell {
    padding: 0.5rem 0.65rem;
    border-radius: 8px;
    background: rgba(148, 163, 184, 0.06);
    border: 1px solid rgba(148, 163, 184, 0.13);
  }
  .sb-ks-lbl {
    font-size: 0.72rem;
    opacity: 0.66;
    margin-bottom: 0.15rem;
  }
  .sb-ks-val {
    font-size: 0.92rem;
    font-weight: 700;
  }

  /* Action Verdict Banner (Stockbit Buy Button Aesthetic) */
  .sb-verdict-pass {
    width: 100%;
    text-align: center;
    padding: 0.55rem 0.75rem;
    border-radius: 8px;
    background: #00ba88;
    color: #ffffff;
    font-weight: 700;
    font-size: 0.88rem;
    margin-top: 0.4rem;
  }
  .sb-verdict-block {
    width: 100%;
    text-align: center;
    padding: 0.55rem 0.75rem;
    border-radius: 8px;
    background: rgba(242, 54, 69, 0.18);
    border: 1px solid #f23645;
    color: #f23645;
    font-weight: 700;
    font-size: 0.85rem;
    margin-top: 0.4rem;
  }

  /* Bottom Market Ticker Tape */
  .sb-tape {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 1.05rem;
    padding: 0.45rem 0.85rem;
    border-radius: 8px;
    background: var(--secondary-background-color, rgba(19, 23, 34, 0.92));
    border: 1px solid rgba(148, 163, 184, 0.16);
    font-size: 0.78rem;
    font-variant-numeric: tabular-nums;
    margin-top: 0.65rem;
  }

  /* Compact Left-Rail Watchlist Buttons */
  div[data-testid="stButton"] > button {
    padding: 0.32rem 0.6rem !important;
    font-size: 0.81rem !important;
    font-variant-numeric: tabular-nums !important;
    border-radius: 7px !important;
  }

  /* Stockbit-style Pill Controls (hide radio circle dots on horizontal radios) */
  div[role="radiogroup"][aria-orientation="horizontal"] {
    gap: 0.35rem !important;
  }
  div[role="radiogroup"] > label {
    padding: 0.24rem 0.68rem !important;
    border-radius: 999px !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    background: rgba(148, 163, 184, 0.06) !important;
    margin-right: 0.2rem !important;
    transition: all 0.12s ease-in-out;
  }
  div[role="radiogroup"] > label > div:first-child {
    display: none !important;
  }
  div[role="radiogroup"] > label p {
    font-size: 0.8rem !important;
    font-weight: 600 !important;
  }
  div[role="radiogroup"] > label:has(input:checked) {
    border-color: #00ba88 !important;
    background: rgba(0, 186, 136, 0.16) !important;
    color: #00ba88 !important;
  }
  div[role="radiogroup"] > label:has(input:checked) p {
    color: #00ba88 !important;
  }
</style>
"""

_HTTP_SESSION = requests.Session()
_HTTP_SESSION.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
})


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _secret_str(key: str, default: str = "") -> str:
    try:
        val = st.secrets.get(key, default)
        return str(val).strip() if val is not None else default
    except Exception:  # noqa: BLE001
        return default


def _require_auth() -> None:
    st.markdown(TERMINAL_CSS, unsafe_allow_html=True)
    expected = _secret_str("dashboard_password")
    if not expected:
        st.error(
            "Dashboard is locked: `dashboard_password` is missing in Streamlit Secrets. "
            "Configure `dashboard_password` and `data_base_url` in `.streamlit/secrets.toml` or App Secrets."
        )
        st.stop()

    if st.session_state.get("authenticated"):
        return

    _, center_col, _ = st.columns([1.2, 1.6, 1.2])
    with center_col:
        st.markdown(
            '<div class="sb-panel" style="margin-top:3rem;text-align:center;">'
            '<div style="font-size:1.3rem;font-weight:800;color:#00ba88;">IDX INTELLIGENCE PRO</div>'
            '<div style="font-size:0.83rem;opacity:0.72;margin-top:0.25rem;">Quantitative Multi-Agent IDX Terminal</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        with st.form("login_form", clear_on_submit=False):
            pw = st.text_input("Terminal Password", type="password", autocomplete="current-password")
            submitted = st.form_submit_button("Unlock Terminal", use_container_width=True, type="primary")
        if submitted:
            if verify_password(pw, expected):
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("Invalid password.")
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


@st.cache_data(ttl=180, show_spinner=False)
def fetch_yahoo_ohlcv(ticker: str, interval: str, range_override: str = "") -> list[dict[str, Any]]:
    """Fetch delayed intraday/daily OHLCV bars from Yahoo Finance v8 chart API (3-min cache, fast timeout)."""
    sym = str(ticker or "").strip().upper().removesuffix(".JK")
    if not sym:
        return []
    yf_interval, yf_range, _ = yahoo_chart_params_for_interval(interval)
    if range_override:
        yf_range = range_override
    params = {"interval": yf_interval, "range": yf_range, "includePrePost": "false"}
    for host in ("query2.finance.yahoo.com", "query1.finance.yahoo.com"):
        try:
            resp = _HTTP_SESSION.get(
                f"https://{host}/v8/finance/chart/{sym}.JK",
                params=params,
                timeout=4,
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
        margin=dict(l=8, r=52, t=26, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=11)),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.11)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.11)", zeroline=False)
    return fig


def _fmt_idr(val: Any) -> str:
    try:
        if val is None or pd.isna(val):
            return "N/A"
        return f"Rp {float(val):,.0f}"
    except Exception:  # noqa: BLE001
        return "N/A"


def _fmt_num_plain(val: Any) -> str:
    try:
        if val is None or pd.isna(val):
            return "-"
        return f"{float(val):,.0f}"
    except Exception:  # noqa: BLE001
        return "-"


def _select_ticker(sym: str) -> None:
    clean = str(sym or "").strip().upper().removesuffix(".JK")
    if clean:
        st.session_state["selected_ticker"] = clean
        st.query_params["ticker"] = clean


def _on_top_search() -> None:
    raw = str(st.session_state.get("top_ticker_search") or "").strip()
    if raw:
        _select_ticker(raw)
    st.session_state["top_ticker_search"] = ""


def _sync_tf_from(widget_key: str) -> None:
    chosen = st.session_state.get(widget_key)
    if chosen in INTERVAL_OPTIONS:
        st.session_state["active_tf"] = chosen


@st.cache_data(ttl=180, show_spinner=False)
def _compute_cached_indicators_and_smc(
    raw_records: list[dict[str, Any]],
    pivot_span: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    df_ind = prepare_ohlcv_indicators(raw_records)
    if not df_ind.empty:
        df_ind = df_ind.tail(520).reset_index(drop=True)
    smc = analyze_market_structure(df_ind, pivot_span=int(pivot_span))
    return df_ind, smc


def _get_ohlcv_and_smc(
    selected: str,
    candle_tf: str,
    doc: dict[str, Any] | None,
    pivot_span: int,
) -> tuple[pd.DataFrame, dict[str, Any], str]:
    if candle_tf == "1D" and doc and doc.get("ohlcv_records"):
        live_1d = fetch_yahoo_ohlcv(selected, "1D", range_override="5d")
        if live_1d:
            raw_records = merge_ohlcv_records(doc["ohlcv_records"], live_1d)
            source_label = "Exported 1D + Live Yahoo 1D (15m delayed)"
        else:
            raw_records = doc["ohlcv_records"]
            source_label = "Exported 1D snapshot (`data` branch)"
    else:
        raw_records = fetch_yahoo_ohlcv(selected, candle_tf)
        if not raw_records and candle_tf == "1D" and doc and doc.get("ohlcv_records"):
            raw_records = doc["ohlcv_records"]
            source_label = "Exported 1D snapshot (`data` branch)"
        else:
            source_label = f"Delayed Yahoo `{candle_tf}` (WIB, ~15m exchange delay)"
    df_ind, smc = _compute_cached_indicators_and_smc(raw_records, int(pivot_span))
    return df_ind, smc, source_label


def _render_overview_area_chart(
    selected: str,
    df_plot: pd.DataFrame,
    candle_tf: str,
    level_specs: list[tuple[str, Any, str, str]],
) -> None:
    """Render Stockbit-style green/red mountain gradient chart with baseline & right price tag."""
    if df_plot.empty:
        st.info(f"No `{candle_tf}` chart bars returned for `{selected}.JK` right now.")
        return

    x_range, y_range = compute_initial_viewport(
        df_plot,
        timeframe=candle_tf,
        vertical_pad_pct=10.0,
        use_category_index=True,
    )
    visible_n = 90 if candle_tf != "1D" else 130
    sub = df_plot.tail(min(visible_n, len(df_plot)))
    ref_price = float(sub["Open"].iloc[0]) if "Open" in sub.columns and pd.notna(sub["Open"].iloc[0]) else float(sub["Close"].iloc[0])
    last_close = float(df_plot["Close"].iloc[-1])
    is_up = last_close >= ref_price

    line_col = "#00ba88" if is_up else "#f23645"
    fill_col = "rgba(0, 186, 136, 0.17)" if is_up else "rgba(242, 54, 69, 0.18)"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df_plot["BarLabel"],
            y=df_plot["Close"],
            mode="lines",
            name=f"{selected} ({candle_tf})",
            line=dict(color=line_col, width=2.0),
            fill="tozeroy",
            fillcolor=fill_col,
            hovertemplate="%{x}<br><b>Rp %{y:,.0f}</b><extra></extra>",
        )
    )
    fig.add_hline(
        y=ref_price,
        line_dash="dot",
        line_color="rgba(148, 163, 184, 0.45)",
        annotation_text=f"Ref {ref_price:,.0f}",
        annotation_position="top left",
    )
    for label, lvl, color, dash in level_specs:
        if isinstance(lvl, (int, float)) and float(lvl) > 0:
            fig.add_hline(
                y=float(lvl),
                line_color=color,
                line_dash=dash,
                line_width=1.1,
                annotation_text=f"{label} {float(lvl):,.0f}",
                annotation_position="right",
            )

    _apply_transparent_theme(fig, height=390)
    fig.update_layout(
        showlegend=False,
        dragmode="pan",
        spikedistance=-1,
        annotations=list(fig.layout.annotations)
        + [
            dict(
                xref="paper",
                yref="y",
                x=1.0,
                y=last_close,
                text=f"<b> {last_close:,.0f} </b>",
                showarrow=False,
                xanchor="left",
                bgcolor=line_col,
                font=dict(color="#ffffff", size=11),
                borderpad=3,
            )
        ],
    )
    fig.update_xaxes(
        type="category",
        nticks=8,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikedash="dot",
        spikethickness=1,
        spikecolor="rgba(148,163,184,0.55)",
    )
    if x_range is not None:
        fig.update_xaxes(range=x_range)
    fig.update_yaxes(side="right", fixedrange=False, range=y_range)
    st.plotly_chart(fig, use_container_width=True, config=TRADINGVIEW_CHART_CONFIG)


def _render_pro_candlestick_chart(
    selected: str,
    df_plot: pd.DataFrame,
    candle_tf: str,
    chart_height: int,
    vertical_pad_pct: float,
    level_specs: list[tuple[str, Any, str, str]],
    smc_data: dict[str, Any] | None = None,
    smc_layers: dict[str, bool] | None = None,
) -> None:
    if df_plot.empty:
        st.warning(f"No `{candle_tf}` candles returned for `{selected}.JK`. Switch to TradingView or `1D`.")
        return

    layers = smc_layers or {}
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
        vertical_spacing=0.035,
        row_heights=[0.60, 0.20, 0.20],
    )
    fig.add_trace(
        go.Candlestick(
            x=x_vals,
            open=df_plot["Open"],
            high=df_plot["High"],
            low=df_plot["Low"],
            close=df_plot["Close"],
            name=f"{selected} ({candle_tf})",
            increasing_line_color="#00ba88",
            increasing_fillcolor="#00ba88",
            decreasing_line_color="#f23645",
            decreasing_fillcolor="#f23645",
        ),
        row=1,
        col=1,
    )
    for col_name, color in (("EMA10", "#38bdf8"), ("SMA20", "#3b82f6"), ("SMA50", "#f59e0b"), ("SMA200", "#a855f7")):
        if col_name in df_plot.columns and df_plot[col_name].notna().any():
            fig.add_trace(
                go.Scatter(x=x_vals, y=df_plot[col_name], mode="lines", name=col_name, line=dict(width=1.3, color=color)),
                row=1,
                col=1,
            )

    # --- SMC Overlays (Strictly when smc_data is provided for AI-analyzed stocks) ---
    if smc_data and smc_data.get("available"):
        if layers.get("ob", True):
            for ob in smc_data.get("order_blocks") or []:
                is_bull = ob.get("kind") == "bullish"
                fill_c = "rgba(0, 186, 136, 0.14)" if is_bull else "rgba(242, 54, 69, 0.14)"
                line_c = "rgba(0, 186, 136, 0.52)" if is_bull else "rgba(242, 54, 69, 0.52)"
                txt_c = "#00ba88" if is_bull else "#f23645"
                fig.add_shape(
                    type="rect",
                    x0=ob["start_label"],
                    x1=ob["end_label"],
                    y0=ob["bottom"],
                    y1=ob["top"],
                    fillcolor=fill_c,
                    line=dict(color=line_c, width=1),
                    layer="below",
                    row=1,
                    col=1,
                )
                fig.add_annotation(
                    x=ob["end_label"],
                    y=(float(ob["bottom"]) + float(ob["top"])) / 2.0,
                    text=f"<b>{ob['label']}</b>",
                    showarrow=False,
                    xanchor="right",
                    font=dict(size=9.5, color=txt_c),
                    row=1,
                    col=1,
                )

        if layers.get("fvg", True):
            for fvg in smc_data.get("fvgs") or []:
                is_bull = fvg.get("kind") == "bullish"
                fill_c = "rgba(56, 189, 248, 0.12)" if is_bull else "rgba(245, 158, 11, 0.12)"
                line_c = "rgba(56, 189, 248, 0.45)" if is_bull else "rgba(245, 158, 11, 0.45)"
                txt_c = "#38bdf8" if is_bull else "#f59e0b"
                fig.add_shape(
                    type="rect",
                    x0=fvg["start_label"],
                    x1=fvg["end_label"],
                    y0=fvg["bottom"],
                    y1=fvg["top"],
                    fillcolor=fill_c,
                    line=dict(color=line_c, width=1, dash="dot"),
                    layer="below",
                    row=1,
                    col=1,
                )
                fig.add_annotation(
                    x=fvg["end_label"],
                    y=(float(fvg["bottom"]) + float(fvg["top"])) / 2.0,
                    text=f"{fvg['label']}",
                    showarrow=False,
                    xanchor="right",
                    font=dict(size=9, color=txt_c),
                    row=1,
                    col=1,
                )

        if layers.get("breaks", True):
            for brk in smc_data.get("breaks") or []:
                is_bull = brk.get("direction") == "bullish"
                col = "#00ba88" if is_bull else "#f23645"
                is_choch = brk.get("type") == "CHoCH"
                fig.add_shape(
                    type="line",
                    x0=brk["from_label"],
                    x1=brk["to_label"],
                    y0=brk["price"],
                    y1=brk["price"],
                    line=dict(color=col, width=1.8 if is_choch else 1.3, dash="solid" if is_choch else "dot"),
                    row=1,
                    col=1,
                )
                fig.add_annotation(
                    x=brk["mid_label"],
                    y=brk["price"],
                    text=f"<b>{brk['label']}</b>",
                    showarrow=False,
                    yshift=8 if is_bull else -8,
                    font=dict(size=9.5, color=col),
                    row=1,
                    col=1,
                )

        if layers.get("swings", True):
            high_sw = [s for s in (smc_data.get("swings") or []) if s.get("kind") == "high"]
            low_sw = [s for s in (smc_data.get("swings") or []) if s.get("kind") == "low"]
            if high_sw:
                h_cols = ["#00ba88" if s["tag"] == "HH" else ("#f23645" if s["tag"] == "LH" else "#94a3b8") for s in high_sw]
                fig.add_trace(
                    go.Scatter(
                        x=[s["bar_label"] for s in high_sw],
                        y=[s["price"] for s in high_sw],
                        mode="markers+text",
                        text=[s["tag"] for s in high_sw],
                        textposition="top center",
                        textfont=dict(size=10, color=h_cols),
                        marker=dict(symbol="triangle-down", size=6, color=h_cols),
                        name="Swing Highs",
                        hovertemplate="<b>%{text}</b><br>%{x}<br>Rp %{y:,.0f}<extra></extra>",
                    ),
                    row=1,
                    col=1,
                )
            if low_sw:
                l_cols = ["#00ba88" if s["tag"] == "HL" else ("#f23645" if s["tag"] == "LL" else "#94a3b8") for s in low_sw]
                fig.add_trace(
                    go.Scatter(
                        x=[s["bar_label"] for s in low_sw],
                        y=[s["price"] for s in low_sw],
                        mode="markers+text",
                        text=[s["tag"] for s in low_sw],
                        textposition="bottom center",
                        textfont=dict(size=10, color=l_cols),
                        marker=dict(symbol="triangle-up", size=6, color=l_cols),
                        name="Swing Lows",
                        hovertemplate="<b>%{text}</b><br>%{x}<br>Rp %{y:,.0f}<extra></extra>",
                    ),
                    row=1,
                    col=1,
                )

    for label, lvl, color, dash in level_specs:
        if isinstance(lvl, (int, float)) and float(lvl) > 0:
            fig.add_hline(
                y=float(lvl),
                line_color=color,
                line_dash=dash,
                annotation_text=f"{label}: {float(lvl):,.0f}",
                row=1,
                col=1,
            )

    if df_plot["RSI14"].notna().any():
        fig.add_trace(go.Scatter(x=x_vals, y=df_plot["RSI14"], name="RSI(14)", line=dict(color="#818cf8", width=1.5)), row=2, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="rgba(242,54,69,0.55)", row=2, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="rgba(0,186,136,0.55)", row=2, col=1)

    if df_plot["MACD_line"].notna().any():
        hist_colors = ["#00ba88" if (v or 0) >= 0 else "#f23645" for v in df_plot["MACD_hist"].fillna(0)]
        fig.add_trace(go.Bar(x=x_vals, y=df_plot["MACD_hist"], name="MACD Hist", marker_color=hist_colors), row=3, col=1)
        fig.add_trace(go.Scatter(x=x_vals, y=df_plot["MACD_line"], name="MACD", line=dict(color="#38bdf8", width=1.3)), row=3, col=1)
        fig.add_trace(go.Scatter(x=x_vals, y=df_plot["MACD_signal"], name="Signal", line=dict(color="#fb923c", width=1.3)), row=3, col=1)

    _apply_transparent_theme(fig, height=chart_height)
    fig.update_layout(
        xaxis_rangeslider_visible=False,
        dragmode="pan",
        spikedistance=-1,
    )
    fig.update_xaxes(
        type="category",
        nticks=9,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikedash="dot",
        spikethickness=1,
        spikecolor="rgba(148,163,184,0.55)",
    )
    if x_range is not None:
        fig.update_xaxes(range=x_range)

    fig.update_yaxes(side="right", fixedrange=False, range=y_range, row=1, col=1)
    fig.update_yaxes(side="right", fixedrange=True, row=2, col=1)
    fig.update_yaxes(side="right", fixedrange=True, row=3, col=1)
    st.plotly_chart(fig, use_container_width=True, config=TRADINGVIEW_CHART_CONFIG)


def _render_keystats_html(pairs: list[tuple[str, str]]) -> None:
    cells = "".join(
        f'<div class="sb-ks-cell"><div class="sb-ks-lbl">{_esc(lbl)}</div><div class="sb-ks-val">{_esc(val)}</div></div>'
        for lbl, val in pairs
    )
    st.markdown(f'<div class="sb-ks-grid">{cells}</div>', unsafe_allow_html=True)


def _render_screener_tab(
    index_doc: dict[str, Any] | None,
    scanner_doc: dict[str, Any] | None,
    brief_doc: dict[str, Any] | None,
    watchlist: list[dict[str, Any]],
) -> None:
    if brief_doc and isinstance(brief_doc.get("macro"), dict):
        macro = brief_doc["macro"]
        cols = st.columns(min(4, max(1, len(macro))))
        for col, (label, item) in zip(cols, list(macro.items())[:4]):
            close = item.get("close") if isinstance(item, dict) else None
            chg = item.get("change_pct") if isinstance(item, dict) else None
            val_str = f"{close:,.2f}" if isinstance(close, (int, float)) else "N/A"
            delta_str = f"{chg:+.2f}%" if isinstance(chg, (int, float)) else None
            col.metric(label, val_str, delta=delta_str)
        if brief_doc.get("brief_text"):
            with st.expander(f"Morning Brief Digest ({brief_doc.get('as_of', '-')})", expanded=False):
                st.markdown(brief_doc["brief_text"])

    s_left, s_right = st.columns([3.2, 1.8], gap="medium")
    with s_left:
        st.markdown("##### IDX80 / LQ45 Setup Screener")
        if scanner_doc:
            st.caption(
                f"Universe: **{scanner_doc.get('universe', 'IDX80')}** • "
                f"Bar: **{scanner_doc.get('as_of', '-')}** • "
                f"Hits: **{scanner_doc.get('hit_count', 0)}** / {scanner_doc.get('usable', 0)} liquid stocks"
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
                chosen_setup = st.multiselect("Filter by setup rule", options=all_setups, default=[])
                if chosen_setup:
                    df_scan = df_scan[df_scan["Setups"].apply(lambda x: any(sel in str(x) for sel in chosen_setup))]
                st.dataframe(df_scan, use_container_width=True, hide_index=True, height=340)
            else:
                st.info("No setups triggered in the latest scanner snapshot.")
        else:
            st.info("Scanner JSON (`scanner/latest.json`) is not published on the `data` branch yet.")

    with s_right:
        st.markdown("##### Sector Liquidity Flow (5D vs 20D)")
        flows = (brief_doc or {}).get("sector_flows") or {}
        if isinstance(flows, dict) and flows:
            sorted_items = sorted(flows.items(), key=lambda kv: float(kv[1]), reverse=True)
            sectors = [k for k, _ in sorted_items]
            vals = [round(float(v), 2) for _, v in sorted_items]
            fig_hm = go.Figure(
                data=go.Heatmap(
                    z=[[v] for v in vals],
                    x=["Flow %"],
                    y=sectors,
                    colorscale=[[0.0, "#f23645"], [0.5, "#1e293b"], [1.0, "#00ba88"]],
                    zmid=0.0,
                    text=[[f"{v:+.2f}%"] for v in vals],
                    texttemplate="%{text}",
                    hovertemplate="%{y}: %{z:+.2f}%<extra></extra>",
                    showscale=False,
                )
            )
            fig_hm.update_yaxes(autorange="reversed")
            _apply_transparent_theme(fig_hm, height=max(260, 44 * len(sectors) + 40))
            st.plotly_chart(fig_hm, use_container_width=True)
        else:
            st.info("Run `Morning Brief` once in GitHub Actions to populate sector liquidity flows.")

    st.markdown("##### Watchlist Threshold Distances")
    quotes = (scanner_doc or {}).get("quotes") or {}
    idx_tickers = (index_doc or {}).get("tickers") or []
    wl_rows = compute_watchlist_distances(watchlist, quotes=quotes, index_tickers=idx_tickers)
    if wl_rows:
        st.dataframe(pd.DataFrame(wl_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No watchlist entries configured.")


def _render_paper_portfolio_tab(base_url: str, local_dir: str, scanner_doc: dict[str, Any] | None) -> None:
    gist_id = _secret_str("paper_gist_id")
    gist_tok = _secret_str("paper_gist_token") or _secret_str("github_pat")
    local_path = _secret_str("paper_ledger_path")

    ledger = fetch_private_ledger(gist_id, gist_tok, local_path)
    if not ledger:
        st.warning("Unable to load private paper ledger from the configured secret source.")
        return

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
                line=dict(color="#00ba88", width=2),
                fill="tozeroy",
                fillcolor="rgba(0,186,136,0.14)",
                name="Equity",
            )
        )
        fig_eq.update_layout(title="Equity Curve (Realized + Mark-to-Market)", dragmode="pan")
        _apply_transparent_theme(fig_eq, height=300)
        st.plotly_chart(fig_eq, use_container_width=True, config=TRADINGVIEW_CHART_CONFIG)

    c_open, c_hist = st.columns(2, gap="medium")
    with c_open:
        st.markdown("##### Open Positions")
        if metrics["open_positions"]:
            st.dataframe(pd.DataFrame(metrics["open_positions"]), use_container_width=True, hide_index=True)
        else:
            st.info("No open paper positions.")

    with c_hist:
        st.markdown("##### R-Multiple Distribution")
        r_vals = metrics["r_multiples"]
        if r_vals:
            fig_r = go.Figure(go.Histogram(x=r_vals, nbinsx=10, marker_color="#00ba88", name="R-Multiple"))
            fig_r.add_vline(x=0.0, line_dash="dash", line_color="rgba(148,163,184,0.8)")
            _apply_transparent_theme(fig_r, height=280)
            st.plotly_chart(fig_r, use_container_width=True)
        else:
            st.info("Close at least one trade with a Stop Loss to plot R-multiples.")

    if metrics["closed_trades"]:
        with st.expander(f"Closed Trades History ({metrics['closed_count']})", expanded=False):
            st.dataframe(pd.DataFrame(metrics["closed_trades"]), use_container_width=True, hide_index=True)


def main() -> None:
    _require_auth()

    base_url = _secret_str("data_base_url")
    local_dir = _secret_str("local_data_dir")

    index_doc = fetch_json_doc("index.json", base_url, local_dir)
    scanner_doc = fetch_json_doc("scanner/latest.json", base_url, local_dir)
    brief_doc = fetch_json_doc("morning_brief/latest.json", base_url, local_dir)

    analyzed_list = (index_doc or {}).get("tickers") or []
    analyzed_set = {str(t.get("ticker", "")).upper() for t in analyzed_list if t.get("ticker")}
    watchlist_items = (index_doc or {}).get("watchlist") or _load_watchlist_safe(ROOT_DIR / "watchlist.json")
    wl_by_ticker = {str(w.get("ticker", "")).upper(): w for w in watchlist_items if isinstance(w, dict) and w.get("ticker")}
    scanner_hits = (scanner_doc or {}).get("hits") or []
    scanner_quotes = (scanner_doc or {}).get("quotes") or {}

    all_rail = build_watchlist_rail_items(
        watchlist=watchlist_items,
        quotes=scanner_quotes,
        scanner_hits=scanner_hits,
        analyzed_tickers=analyzed_list,
        mode="watchlist",
    )
    default_sym = all_rail[0]["ticker"] if all_rail else "BBRI"

    qp_ticker = str(st.query_params.get("ticker") or "").strip().upper().removesuffix(".JK")
    if "selected_ticker" not in st.session_state:
        st.session_state["selected_ticker"] = qp_ticker or default_sym
    elif qp_ticker and qp_ticker != st.session_state["selected_ticker"] and "qp_synced" not in st.session_state:
        st.session_state["selected_ticker"] = qp_ticker
        st.session_state["qp_synced"] = True

    selected = str(st.session_state["selected_ticker"] or default_sym).upper()
    st.query_params["ticker"] = selected

    doc = fetch_json_doc(f"analyses/{selected}/latest.json", base_url, local_dir)
    wl_entry = wl_by_ticker.get(selected) or {}
    scan_quote = scanner_quotes.get(selected) if isinstance(scanner_quotes, dict) else None
    hit_entry = next((h for h in scanner_hits if str(h.get("ticker", "")).upper() == selected), None)

    tech = (doc or {}).get("technical") or {}
    fund = (doc or {}).get("fundamentals") or {}
    plan = (doc or {}).get("trader_plan") or {}
    risk = (doc or {}).get("risk_check") or {}
    tm = (doc or {}).get("time_machine") or {}
    hist = (doc or {}).get("history_backtest") or {}
    dec = (doc or {}).get("portfolio_decision") or {}
    vflow = (doc or {}).get("volume_flow") or {}

    company_name = str(
        (doc or {}).get("company_name")
        or wl_entry.get("name")
        or wl_entry.get("sector")
        or (scan_quote or {}).get("sector")
        or f"{selected} Tbk."
    )
    sector_name = str((doc or {}).get("sector") or wl_entry.get("sector") or (scan_quote or {}).get("sector") or "IDX Equity")
    rating = str(dec.get("rating") or "").upper()
    verdict = str(risk.get("verdict") or "").upper()

    if "active_tf" not in st.session_state:
        st.session_state["active_tf"] = "1D"
    if "smc_pivot_span" not in st.session_state:
        st.session_state["smc_pivot_span"] = 4

    df_active, smc_data, source_label = _get_ohlcv_and_smc(
        selected=selected,
        candle_tf=st.session_state["active_tf"],
        doc=doc,
        pivot_span=int(st.session_state["smc_pivot_span"]),
    )

    # --- Top Stockbit-Style Terminal Ribbon ---
    top_left, top_jump, top_actions = st.columns([4.4, 1.3, 1.1], gap="small")
    with top_left:
        pills: list[str] = [f'<span class="sb-tag sb-tag-green">{_esc(sector_name)}</span>']
        if rating and rating != "N/A":
            r_cls = "sb-tag-green" if rating in {"BUY", "OVERWEIGHT"} else ("sb-tag-red" if rating in {"SELL", "UNDERWEIGHT"} else "sb-tag-amber")
            pills.append(f'<span class="sb-tag {r_cls}">AI: {_esc(rating)}</span>')
        if verdict in {"PASS", "BLOCK"}:
            v_cls = "sb-tag-green" if verdict == "PASS" else "sb-tag-red"
            pills.append(f'<span class="sb-tag {v_cls}">Risk Gate: {_esc(verdict)}</span>')
        if smc_data and smc_data.get("available"):
            bias_up = str(smc_data.get("trend_bias") or "neutral").upper()
            last_brk = smc_data.get("last_break")
            brk_suffix = f" · {last_brk['label']}" if isinstance(last_brk, dict) and last_brk.get("label") else ""
            s_cls = "sb-tag-green" if bias_up == "BULLISH" else ("sb-tag-red" if bias_up == "BEARISH" else "sb-tag-blue")
            pills.append(f'<span class="sb-tag {s_cls}">SMC: {_esc(bias_up + brk_suffix)}</span>')
        for s_tag in (hit_entry or {}).get("setups") or []:
            pills.append(f'<span class="sb-tag sb-tag-blue">{_esc(s_tag)}</span>')
        if selected in wl_by_ticker:
            pills.append('<span class="sb-tag sb-tag-amber">★ Watchlist</span>')

        st.markdown(
            f'<div class="sb-topbar">'
            f'<span class="sb-brand">⚡ IDX PRO</span>'
            f'<span class="sb-top-sym">{_esc(selected)}</span>'
            f'<span class="sb-top-name">{_esc(company_name)}</span>'
            f'{"".join(pills)}'
            f"</div>",
            unsafe_allow_html=True,
        )

    with top_jump:
        st.text_input(
            "Jump Ticker",
            key="top_ticker_search",
            placeholder="🔍 Search ticker (e.g. BBCA) ↵",
            label_visibility="collapsed",
            on_change=_on_top_search,
        )

    with top_actions:
        a1, a2 = st.columns(2, gap="small")
        if a1.button("🔄 Sync", use_container_width=True, help="Refresh cached market & analysis JSON"):
            fetch_json_doc.clear()
            fetch_yahoo_ohlcv.clear()
            _compute_cached_indicators_and_smc.clear()
            fetch_private_ledger.clear()
            st.rerun()
        if a2.button("Exit", use_container_width=True, help="Lock terminal"):
            st.session_state["authenticated"] = False
            st.rerun()

    # --- Reference Levels (AI Plan first, else Watchlist) ---
    if doc and plan:
        level_specs = [
            ("AI Entry", plan.get("entry_mid"), "#00ba88", "dot"),
            ("Stop Loss", plan.get("stop_loss"), "#f23645", "dash"),
            ("Target", plan.get("target_price"), "#10b981", "dash"),
        ]
    elif wl_entry:
        level_specs = [
            ("Buy <", wl_entry.get("buy_below"), "#00ba88", "dot"),
            ("Stop", wl_entry.get("stop_loss"), "#f23645", "dash"),
            ("Sell >", wl_entry.get("sell_above"), "#10b981", "dash"),
        ]
    else:
        level_specs = []

    # =========================================================================
    # 3-COLUMN STOCKBIT WORKSPACE: [Watchlist Rail | Center Chart/Tabs | Right Flow/Order]
    # =========================================================================
    col_rail, col_center, col_right = st.columns([1.15, 3.45, 1.45], gap="medium")

    # ---------------- LEFT RAIL: WATCHLIST / SCANNER / AI ★ ----------------
    with col_rail:
        rail_mode_label = st.radio(
            "List Source",
            options=["Watchlist", "Scanner", "AI ★"],
            index=0,
            horizontal=True,
            label_visibility="collapsed",
        )
        mode_map = {"Watchlist": "watchlist", "Scanner": "scanner", "AI ★": "analyzed"}
        rail_items = build_watchlist_rail_items(
            watchlist=watchlist_items,
            quotes=scanner_quotes,
            scanner_hits=scanner_hits,
            analyzed_tickers=analyzed_list,
            mode=mode_map[rail_mode_label],
        )
        rail_filter = st.text_input("Filter list", value="", placeholder="Filter list...", label_visibility="collapsed").strip().upper()
        if rail_filter:
            rail_items = [it for it in rail_items if rail_filter in it["ticker"] or rail_filter in it["sector"].upper()]

        with st.container(height=685, border=True):
            if not rail_items:
                st.caption("No stocks in this list yet. Run `/scan` or `/analyze BBRI` via Telegram.")
            for item in rail_items:
                sym = item["ticker"]
                p_str = _fmt_num_plain(item["price"])
                chg = item["change_pct"]
                if isinstance(chg, (int, float)):
                    arrow = "+" if chg > 0 else ""
                    c_str = f"{arrow}{chg:.2f}%"
                else:
                    c_str = ""
                star = "★ " if item["is_analyzed"] else ""
                btn_lbl = f"{star}{sym}  ·  {p_str}  {c_str}".strip()
                if st.button(
                    btn_lbl,
                    key=f"rail_btn_{rail_mode_label}_{sym}",
                    use_container_width=True,
                    type="primary" if sym == selected else "secondary",
                ):
                    _select_ticker(sym)
                    st.rerun()

    # ---------------- CENTER WORKSPACE: HERO + TABS ----------------
    with col_center:
        latest_candle_close = float(df_active["Close"].iloc[-1]) if not df_active.empty else None
        latest_bar_label = str(df_active["BarLabel"].iloc[-1]) if (not df_active.empty and "BarLabel" in df_active.columns) else "-"

        spot_price = (
            latest_candle_close
            if latest_candle_close is not None
            else (
                float(tech["price"])
                if isinstance(tech.get("price"), (int, float))
                else (
                    float(scan_quote["close"])
                    if isinstance((scan_quote or {}).get("close"), (int, float))
                    else None
                )
            )
        )
        if st.session_state["active_tf"] == "1D" and len(df_active) >= 2 and float(df_active["Close"].iloc[-2]) > 0:
            chg_1d = round(
                (float(df_active["Close"].iloc[-1]) - float(df_active["Close"].iloc[-2]))
                / float(df_active["Close"].iloc[-2])
                * 100.0,
                2,
            )
        elif isinstance(tech.get("change_1d"), (int, float)):
            chg_1d = float(tech["change_1d"])
        elif isinstance((scan_quote or {}).get("change_pct"), (int, float)):
            chg_1d = float(scan_quote["change_pct"])
        elif len(df_active) >= 2 and float(df_active["Close"].iloc[-2]) > 0:
            chg_1d = round(
                (float(df_active["Close"].iloc[-1]) - float(df_active["Close"].iloc[-2]))
                / float(df_active["Close"].iloc[-2])
                * 100.0,
                2,
            )
        else:
            chg_1d = None

        if isinstance(chg_1d, (int, float)):
            chg_cls = "sb-chg-up" if chg_1d > 0 else ("sb-chg-dn" if chg_1d < 0 else "sb-chg-fl")
            arrow_sym = "↗" if chg_1d > 0 else ("↘" if chg_1d < 0 else "•")
            pts = (spot_price - (spot_price / (1.0 + chg_1d / 100.0))) if (spot_price and chg_1d != -100.0) else 0.0
            chg_html = f'<span class="{chg_cls}">{arrow_sym} {pts:+,.0f} ({chg_1d:+.2f}%)</span>'
        else:
            chg_html = '<span class="sb-chg-fl">• N/A</span>'

        vol_r = vflow.get("vol_ratio_20d") if isinstance(vflow.get("vol_ratio_20d"), (int, float)) else (scan_quote or {}).get("vol_ratio_20d")
        turn_b = (scan_quote or {}).get("turnover_b") or (hit_entry or {}).get("turnover_b")
        rsi_v = tech.get("rsi_14") if isinstance(tech.get("rsi_14"), (int, float)) else (
            float(df_active["RSI14"].iloc[-1]) if (not df_active.empty and pd.notna(df_active["RSI14"].iloc[-1])) else (scan_quote or {}).get("rsi")
        )
        sma20_v = tech.get("sma_20") if isinstance(tech.get("sma_20"), (int, float)) else (
            float(df_active["SMA20"].iloc[-1]) if (not df_active.empty and pd.notna(df_active["SMA20"].iloc[-1])) else (scan_quote or {}).get("ma20")
        )

        st.markdown(
            f'<div class="sb-hero">'
            f'  <div class="sb-hero-left">'
            f'    <div class="sb-avatar">{_esc(selected[:2])}</div>'
            f'    <div>'
            f'      <div class="sb-hero-title">{_esc(selected)} <span class="sb-hero-sub">{_esc(company_name)}</span></div>'
            f'      <div class="sb-hero-price-row">'
            f'        <span class="sb-price-big">{_fmt_num_plain(spot_price)}</span>'
            f'        {chg_html}'
            f'      </div>'
            f'    </div>'
            f'  </div>'
            f'  <div class="sb-micro-stats">'
            f'    <div class="sb-micro-item"><span>Vol 20D</span><b>{f"{float(vol_r):.2f}x" if isinstance(vol_r, (int, float)) else "-"}</b></div>'
            f'    <div class="sb-micro-item"><span>Val</span><b>{f"Rp {float(turn_b):.2f}B" if isinstance(turn_b, (int, float)) else "-"}</b></div>'
            f'    <div class="sb-micro-item"><span>RSI(14)</span><b>{f"{float(rsi_v):.1f}" if isinstance(rsi_v, (int, float)) else "-"}</b></div>'
            f'    <div class="sb-micro-item"><span>SMA20</span><b>{_fmt_num_plain(sma20_v)}</b></div>'
            f'    <div class="sb-micro-item"><span>Bar</span><b>{_esc(latest_bar_label)}</b></div>'
            f'    <div class="sb-micro-item"><span>R:R</span><b>{f"{plan.get('risk_reward_ratio')}x" if plan.get("risk_reward_ratio") else "-"}</b></div>'
            f'  </div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        show_paper = has_private_paper_source(st.secrets)
        tab_names = ["Overview", "Pro Chart", "AI Analysis", "Keystats & News", "Market Screener"] + (
            ["Paper Portfolio"] if show_paper else []
        )
        active_tab = st.radio(
            "Workspace Section",
            options=tab_names,
            horizontal=True,
            key="workspace_section_tab",
            label_visibility="collapsed",
        )

        # --- TAB 1: OVERVIEW (Stockbit Gradient Mountain Chart + Keystats) ---
        if active_tab == "Overview":
            ov_c1, ov_c2 = st.columns([2.4, 2.6], gap="small")
            with ov_c1:
                st.radio(
                    "Overview Timeframe",
                    options=list(INTERVAL_OPTIONS),
                    index=list(INTERVAL_OPTIONS).index(st.session_state["active_tf"]),
                    horizontal=True,
                    key="ov_tf_radio",
                    label_visibility="collapsed",
                    on_change=_sync_tf_from,
                    args=("ov_tf_radio",),
                )
            with ov_c2:
                st.caption(f"{source_label} • Scroll wheel to zoom, drag to pan")

            _render_overview_area_chart(selected, df_active, st.session_state["active_tf"], level_specs)

            st.markdown("##### Keystats")
            ks_pairs = build_keystats_pairs(tech, fund, vflow, plan, quote=scan_quote)
            _render_keystats_html(ks_pairs)

            if dec.get("strategic_summary"):
                st.info(f"**Portfolio Manager ({rating}):** {dec['strategic_summary']}")
            elif not doc:
                st.caption(
                    f"💡 Send `/analyze {selected}` to your Telegram bot to populate AI Bull/Bear thesis, "
                    "fundamental valuation normalized for USD/IDR, and 10,000x Time Machine probabilities."
                )

        # --- TAB 2: PRO CHART (Candlestick + Indicators + SMC OR TradingView Widget) ---
        elif active_tab == "Pro Chart":
            pc1, pc2, pc3, pc4 = st.columns([2.2, 1.8, 0.9, 0.9], gap="small")

            with pc1:
                chart_engine = st.radio(
                    "Chart Engine",
                    options=["Plotly + SMC Levels", "TradingView (Drawing Tools)"],
                    index=0,
                    horizontal=True,
                    label_visibility="collapsed",
                )
            with pc2:
                st.radio(
                    "Pro Timeframe",
                    options=list(INTERVAL_OPTIONS),
                    index=list(INTERVAL_OPTIONS).index(st.session_state["active_tf"]),
                    horizontal=True,
                    key="pro_tf_radio",
                    label_visibility="collapsed",
                    on_change=_sync_tf_from,
                    args=("pro_tf_radio",),
                )
            with pc3:
                with st.popover("⚙️ Scale", use_container_width=True):
                    chart_height = st.slider("Chart Height (px)", min_value=480, max_value=1100, value=660, step=40)
                    vertical_pad_pct = st.slider(
                        "Candle Y-Pad %",
                        min_value=2,
                        max_value=45,
                        value=8,
                        step=1,
                        help="Lower % = taller candles; Higher % = shorter/compressed candles.",
                    )
                    tv_theme = st.radio("TradingView Theme", options=["Dark", "Light"], index=0, horizontal=True)

            smc_layers = {"swings": True, "breaks": True, "ob": True, "fvg": True}
            with pc4:
                with st.popover("📐 SMC", use_container_width=True):
                    smc_layers["swings"] = st.checkbox("Swings (HH/HL/LH/LL)", value=True)
                    smc_layers["breaks"] = st.checkbox("BOS & CHoCH Breaks", value=True)
                    smc_layers["ob"] = st.checkbox("Order Blocks (+OB/-OB)", value=True)
                    smc_layers["fvg"] = st.checkbox("Fair Value Gaps (FVG)", value=True)
                    st.slider(
                        "Pivot Lookback Bars",
                        min_value=2,
                        max_value=8,
                        key="smc_pivot_span",
                    )

            if chart_engine.startswith("Plotly"):
                _render_pro_candlestick_chart(
                    selected=selected,
                    df_plot=df_active,
                    candle_tf=st.session_state["active_tf"],
                    chart_height=chart_height,
                    vertical_pad_pct=float(vertical_pad_pct),
                    level_specs=level_specs,
                    smc_data=smc_data,
                    smc_layers=smc_layers,
                )
            else:
                valid_lvls = [
                    f"**{lbl}:** Rp {float(v):,.0f}"
                    for lbl, v, _, _ in level_specs
                    if isinstance(v, (int, float)) and float(v) > 0
                ]
                if valid_lvls:
                    st.caption("Reference levels: " + "  |  ".join(valid_lvls))
                tv_html = build_tradingview_widget_html(
                    selected,
                    interval=st.session_state["active_tf"],
                    height=chart_height,
                    theme=tv_theme.lower(),
                )
                components.html(tv_html, height=chart_height + 12, scrolling=False)

        # --- TAB 3: AI ANALYSIS & DEBATE ---
        elif active_tab == "AI Analysis":
            if doc:
                if risk.get("reasons"):
                    st.warning("Risk Gatekeeper Block Reasons: " + " | ".join(str(r) for r in risk["reasons"]))
                if risk.get("warnings"):
                    st.info(" Execution Warnings: " + " | ".join(str(w) for w in risk["warnings"]))
                if dec.get("strategic_summary"):
                    st.success(f"**{rating} ({dec.get('time_horizon', 'Swing')}):** {dec['strategic_summary']}")

                b_col, r_col = st.columns(2, gap="medium")
                with b_col:
                    st.markdown(
                        f'<div class="sb-panel"><div style="color:#00ba88;font-weight:700;margin-bottom:0.35rem;">'
                        f"🐂 Bull Researcher Thesis</div>"
                        f'<div style="font-size:0.88rem;line-height:1.55;">{_esc(doc.get("bull_thesis") or "-")}</div></div>',
                        unsafe_allow_html=True,
                    )
                with r_col:
                    st.markdown(
                        f'<div class="sb-panel"><div style="color:#f23645;font-weight:700;margin-bottom:0.35rem;">'
                        f"🐻 Bear Researcher Counter-Thesis</div>"
                        f'<div style="font-size:0.88rem;line-height:1.55;">{_esc(doc.get("bear_thesis") or "-")}</div></div>',
                        unsafe_allow_html=True,
                    )

                if hist.get("available") and isinstance(hist.get("setups"), dict):
                    st.markdown("##### 2-Year Historical Setup Backtest")
                    bt_rows = [
                        {
                            "Setup Rule": name,
                            "Signals (2Y)": stats.get("triggered", 0),
                            "Win Rate %": stats.get("win_rate_pct", 0),
                            "Avg Return %": stats.get("avg_ret_pct", 0),
                        }
                        for name, stats in hist["setups"].items()
                    ]
                    if bt_rows:
                        st.dataframe(pd.DataFrame(bt_rows), use_container_width=True, hide_index=True)
            else:
                st.info(
                    f"No exported multi-agent report for **{selected}** yet. "
                    f"Send `/analyze {selected}` in Telegram to run the 9-node LangGraph debate."
                )

        # --- TAB 4: KEYSTATS & NEWS ---
        elif active_tab == "Keystats & News":
            st.markdown("##### Valuation, Technical & Liquidity Keystats")
            _render_keystats_html(build_keystats_pairs(tech, fund, vflow, plan, quote=scan_quote))
            st.markdown("##### Tagged Catalyst News")
            news_items = (doc or {}).get("news") or []
            if news_items:
                for item in news_items:
                    tags = item.get("tags") or []
                    tag_prefix = " ".join(f"`[{t}]`" for t in tags)
                    title = item.get("title") or "Untitled"
                    source = item.get("source") or "IDX News"
                    link = item.get("link") or ""
                    if link:
                        st.markdown(f"- {tag_prefix} [{title}]({link}) — *{source}*")
                    else:
                        st.markdown(f"- {tag_prefix} {title} — *{source}*")
            else:
                st.info(f"Run `/analyze {selected}` in Telegram to fetch & tag recent news catalysts.")

            if doc:
                with st.expander("Raw Exported JSON Payload", expanded=False):
                    st.json({"fundamentals": fund, "volume_flow": vflow, "trader_plan": plan, "portfolio_decision": dec})

        # --- TAB 5: MARKET SCREENER ---
        elif active_tab == "Market Screener":
            _render_screener_tab(index_doc, scanner_doc, brief_doc, watchlist_items)

        # --- TAB 6: CONDITIONAL PAPER PORTFOLIO ---
        elif show_paper and active_tab == "Paper Portfolio":
            _render_paper_portfolio_tab(base_url, local_dir, scanner_doc)

    # ---------------- RIGHT RAIL: FLOW GAUGE, TIME MACHINE & ORDER SIZER ----------------
    with col_right:
        # 1. Stockbit-style Net Dist <-> Net Acc Flow Meter
        flow = compute_flow_meter_score(vflow, tech, quote=scan_quote)
        f_col = "#00ba88" if flow["tone"] == "green" else ("#f23645" if flow["tone"] == "red" else "#94a3b8")
        st.markdown(
            f'<div class="sb-panel">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;">'
            f'    <span style="font-weight:700;font-size:0.88rem;">Volume & Flow</span>'
            f'    <span style="font-size:0.76rem;font-weight:700;color:{f_col};">{_esc(flow["label"])}</span>'
            f'  </div>'
            f'  <div class="sb-flow-track"><div class="sb-flow-thumb" style="left:{flow["score"]}%;"></div></div>'
            f'  <div class="sb-flow-labels"><span>Net Dist</span><span>Neutral</span><span>Net Acc</span></div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        # 2. Market Structure (SMC) Summary Card — active on all charts ($0 deterministic math)
        if smc_data and smc_data.get("available"):
            bias = str(smc_data.get("trend_bias") or "neutral").upper()
            b_col_hex = "#00ba88" if bias == "BULLISH" else ("#f23645" if bias == "BEARISH" else "#94a3b8")
            lb = smc_data.get("last_break")
            lb_txt = f"{lb['label']} @ {lb['price']:,.0f}" if isinstance(lb, dict) else "No break yet"
            ph = smc_data.get("protected_high")
            pl_sw = smc_data.get("protected_low")
            ph_txt = f"{ph['price']:,.0f} ({ph['tag']})" if isinstance(ph, dict) else "-"
            pl_txt = f"{pl_sw['price']:,.0f} ({pl_sw['tag']})" if isinstance(pl_sw, dict) else "-"
            obs = smc_data.get("order_blocks") or []
            fvgs = smc_data.get("fvgs") or []
            near_ob = f"{obs[-1]['label']} {obs[-1]['bottom']:,.0f}–{obs[-1]['top']:,.0f}" if obs else "None"
            near_fvg = f"{fvgs[-1]['label']} {fvgs[-1]['bottom']:,.0f}–{fvgs[-1]['top']:,.0f}" if fvgs else "None"
            st.markdown(
                f'<div class="sb-panel" style="font-variant-numeric:tabular-nums;">'
                f'  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.3rem;">'
                f'    <span style="font-weight:700;font-size:0.88rem;">Market Structure ({_esc(st.session_state["active_tf"])})</span>'
                f'    <span style="font-size:0.76rem;font-weight:800;color:{b_col_hex};">{_esc(bias)}</span>'
                f'  </div>'
                f'  <div style="font-size:0.78rem;line-height:1.6;">'
                f'    <div style="display:flex;justify-content:space-between;"><span style="opacity:0.68;">Last Break:</span><b>{_esc(lb_txt)}</b></div>'
                f'    <div style="display:flex;justify-content:space-between;"><span style="opacity:0.68;">Swing High:</span><b>{_esc(ph_txt)}</b></div>'
                f'    <div style="display:flex;justify-content:space-between;"><span style="opacity:0.68;">Swing Low:</span><b>{_esc(pl_txt)}</b></div>'
                f'    <div style="display:flex;justify-content:space-between;"><span style="opacity:0.68;">Active OB:</span><b>{_esc(near_ob)}</b></div>'
                f'    <div style="display:flex;justify-content:space-between;"><span style="opacity:0.68;">Active FVG:</span><b>{_esc(near_fvg)}</b></div>'
                f'  </div>'
                f"</div>",
                unsafe_allow_html=True,
            )

        # 3. Swing Time Machine Probability Card
        if doc and tm.get("available"):
            p_win = round(float(tm.get("p_target", 0)) * 100.0, 1)
            p_loss = round(float(tm.get("p_stop", 0)) * 100.0, 1)
            p_flat = max(0.0, round(100.0 - p_win - p_loss, 1))
            avg_r = float(tm.get("avg_r", 0.0))
            r_col = "#00ba88" if avg_r > 0 else ("#f23645" if avg_r < 0 else "#94a3b8")
            st.markdown(
                f'<div class="sb-panel">'
                f'  <div style="display:flex;justify-content:space-between;align-items:center;">'
                f'    <span style="font-weight:700;font-size:0.88rem;">Time Machine (10k)</span>'
                f'    <span style="font-size:0.8rem;font-weight:700;color:{r_col};">{avg_r:+.2f}R</span>'
                f'  </div>'
                f'  <div class="sb-tm-bar">'
                f'    <div style="width:{p_win}%;background:#00ba88;" title="Target First {p_win}%"></div>'
                f'    <div style="width:{p_flat}%;background:#64748b;" title="Neither {p_flat}%"></div>'
                f'    <div style="width:{p_loss}%;background:#f23645;" title="Stop First {p_loss}%"></div>'
                f'  </div>'
                f'  <div style="display:flex;justify-content:space-between;font-size:0.75rem;">'
                f'    <span style="color:#00ba88;font-weight:600;">TP {p_win}%</span>'
                f'    <span style="opacity:0.7;">Hold {p_flat}%</span>'
                f'    <span style="color:#f23645;font-weight:600;">SL {p_loss}%</span>'
                f'  </div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="sb-panel">'
                f'  <div style="font-weight:700;font-size:0.88rem;">Time Machine (10k)</div>'
                f'  <div style="font-size:0.78rem;opacity:0.7;margin-top:0.25rem;">'
                f"Run <code>/analyze {_esc(selected)}</code> in Telegram to unlock 15-day Monte Carlo odds.</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # 3. Stockbit Order-Ticket Style Lot-Size Calculator (Session-Only)
        with st.container(border=True):
            st.markdown("**Position Sizer & Risk Ticket**")
            st.caption("Session-only calculator (never saved).")

            ref_spot = float(spot_price or 1000.0)
            wl_buy = float(wl_entry["buy_below"]) if isinstance(wl_entry.get("buy_below"), (int, float)) and float(wl_entry["buy_below"]) > 0 else None
            wl_sl = float(wl_entry["stop_loss"]) if isinstance(wl_entry.get("stop_loss"), (int, float)) and float(wl_entry["stop_loss"]) > 0 else None
            wl_tp = float(wl_entry["sell_above"]) if isinstance(wl_entry.get("sell_above"), (int, float)) and float(wl_entry["sell_above"]) > 0 else None

            default_entry = float(plan.get("entry_mid") or wl_buy or ref_spot)
            default_sl = float(plan.get("stop_loss") or wl_sl or max(50.0, round(default_entry * 0.95, 0)))
            default_tp = float(plan.get("target_price") or wl_tp or round(default_entry * 1.10, 0))

            budget_jt = st.slider("Capital (Million IDR)", min_value=5, max_value=500, value=50, step=5)
            max_risk_pct = st.slider("Max Risk / Trade (%)", min_value=0.25, max_value=3.0, value=1.0, step=0.25)

            entry_val = st.number_input("Entry Price (Rp)", min_value=1.0, value=default_entry, step=10.0, key=f"en_{selected}")
            s1, s2 = st.columns(2, gap="small")
            sl_val = s1.number_input("Stop Loss", min_value=1.0, value=default_sl, step=10.0, key=f"sl_{selected}")
            tp_val = s2.number_input("Target", min_value=1.0, value=default_tp, step=10.0, key=f"tp_{selected}")

            calc = compute_lot_calculator(
                budget_idr=budget_jt * 1_000_000.0,
                max_risk_pct=max_risk_pct,
                entry_price=entry_val,
                stop_loss=sl_val,
                target_price=tp_val,
                current_price=spot_price,
            )

            st.markdown(
                f'<div style="font-size:0.81rem;line-height:1.65;font-variant-numeric:tabular-nums;">'
                f'<div style="display:flex;justify-content:space-between;"><span style="opacity:0.7;">Max Lots:</span><b>{calc["lots"]} Lot ({calc["shares"]:,} sh)</b></div>'
                f'<div style="display:flex;justify-content:space-between;"><span style="opacity:0.7;">Order Value:</span><b>{_fmt_idr(calc["order_value_idr"])}</b></div>'
                f'<div style="display:flex;justify-content:space-between;"><span style="opacity:0.7;">Max Loss (incl. fee):</span><b style="color:#f23645;">{_fmt_idr(calc["max_loss_idr"])}</b></div>'
                f'<div style="display:flex;justify-content:space-between;"><span style="opacity:0.7;">Live R:R:</span><b>{calc["live_rr"]}x</b></div>'
                f"</div>",
                unsafe_allow_html=True,
            )

            if calc["verdict"] == "PASS" and calc["lots"] > 0:
                st.markdown(
                    f'<div class="sb-verdict-pass">PASS — {calc["lots"]} Lot ({calc["live_rr"]}x R:R)</div>',
                    unsafe_allow_html=True,
                )
                st.code(
                    f"/paperbuy {selected} {int(entry_val)} {calc['lots']} {int(sl_val)} {int(tp_val)}",
                    language="text",
                )
            else:
                reason_short = calc["reasons"][0] if calc.get("reasons") else f"Limited by {calc['limiting_factor']}"
                st.markdown(
                    f'<div class="sb-verdict-block">BLOCK — {_esc(reason_short)}</div>',
                    unsafe_allow_html=True,
                )

    # --- Bottom Running Market Tape (Stockbit Bottom Bar) ---
    tape_parts: list[str] = []
    for m_lbl, m_obj in list(((brief_doc or {}).get("macro") or {}).items())[:4]:
        if isinstance(m_obj, dict) and isinstance(m_obj.get("close"), (int, float)):
            mc = float(m_obj["close"])
            mp = m_obj.get("change_pct")
            col = "#00ba88" if isinstance(mp, (int, float)) and mp > 0 else ("#f23645" if isinstance(mp, (int, float)) and mp < 0 else "#94a3b8")
            mp_str = f" ({mp:+.2f}%)" if isinstance(mp, (int, float)) else ""
            tape_parts.append(f'<span><b>{_esc(m_lbl)}</b> <span style="color:{col};">{mc:,.2f}{mp_str}</span></span>')

    for item in all_rail[:7]:
        if isinstance(item.get("price"), (int, float)):
            ic = item.get("change_pct")
            col = "#00ba88" if isinstance(ic, (int, float)) and ic > 0 else ("#f23645" if isinstance(ic, (int, float)) and ic < 0 else "#94a3b8")
            ic_str = f" {ic:+.2f}%" if isinstance(ic, (int, float)) else ""
            tape_parts.append(
                f'<span><b>{_esc(item["ticker"])}</b> {float(item["price"]):,.0f}'
                f'<span style="color:{col};">{ic_str}</span></span>'
            )

    if tape_parts:
        st.markdown(f'<div class="sb-tape">{"".join(tape_parts)}</div>', unsafe_allow_html=True)

    st.caption(FOOTER_TEXT)


if __name__ == "__main__":
    main()
