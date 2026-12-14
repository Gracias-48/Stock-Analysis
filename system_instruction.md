# System Instructions: IDX Stock Intelligence & Multi-Agent System

## 1. Project Overview
This repository implements an **IDX Stock Intelligence & Quantitative Multi-Agent System** for the Indonesia Stock Exchange (IDX / BEI), combining a Telegram alert/command interface (`scripts/cloudflare_worker.js` + GitHub Actions), structured JSON persistence on an orphan `data` branch (`export_state.py`), and a read-only Streamlit web dashboard (`dashboard/app.py`).

### Engines & Support Modules
1. **Engine 1 — Macro, Liquidity & Catalyst Radar (`morning_brief.py`):**
   - Synthesizes IHSG (`^JKSE`), USD/IDR (`IDR=X`), Gold (`GC=F`), Crude Oil (`CL=F`), 5D vs 20D sector liquidity flows, IDX news headlines (Kontan, CNBC Indonesia, Bisnis.com), and top `IDX80` scanner hits.
   - Exports `data/morning_brief/latest.json` (and `data/scanner/latest.json` when scanner succeeds) to the orphan `data` branch.
2. **Engine 2 — Intraday Price & Volatility Sentry (`price_sentry.py`):**
   - Monitors `watchlist.json` thresholds (`buy_below`, `sell_above`, `stop_loss`, RSI < 30), >= +/-3.5% intraday `pct_move` alerts, and 20D volume surges with daily de-duplication via `daily_alerts.log` (Actions Cache).
   - Enforces official IDX session hours (WIB / UTC+7) internally via `--check-market`.
3. **Engine 3 — Deep Multi-Agent Analyzer (`deep_agent.py`):**
   - LangGraph pipeline: 4 domain analysts (Technical, Fundamentals, News, Volume & Flow) -> Bull vs Bear debate -> `strategy_node` running `strategies/` (`PullbackInUptrend`, `Breakout20D`) -> deterministic `trader_proposal` (`validate_and_normalize_plan` + `size_idx_position`) with Gemini **commentary & news/risk veto only** -> 10,000x Swing Time Machine (skipped when `"Tidak ada setup aktif"`) -> rule-derived 5-Tier `PortfolioDecision` (`BUY` / `OVERWEIGHT` / `HOLD` / `UNDERWEIGHT` / `SELL`, Gemini writes `strategic_summary` only).
   - Never invents price levels when no rule setup fires (emits `"Tidak ada setup aktif"` + `BLOCK`).
   - Exports sanitized schema-v1.0 JSON (including `active_signal`, `strategy_signals`, `strategy_backtest`) to `data/analyses/<TICKER>/latest.json` via `export_state.py` (excluding personal capital and lot counts).
4. **Deterministic Strategy & Backtest Engine (`strategies/`, `backtest/`):**
   - `strategies/base.py`, `strategies/levels.py`, `strategies/pullback.py`, `strategies/breakout.py`: Strictly causal rule-based setups with zero lookahead and BEI tick snapping.
   - `backtest/engine.py`, `backtest/cache.py`, `backtest/__main__.py`: Causal `T`-close signal -> `T+1`-open walk-forward backtester with stop-first, gap-below-stop open fills, BEI ARA/ARB lock simulation, `0.15%`/`0.25%` fees, 100-share lots, 60/40 In-Sample / Out-of-Sample reporting, and `data/backtests/<strategy>_<date>.json` persistence.
5. **Broad Market Scanner (`idx_scanner.py`):**
   - Scans 2Y daily bars over IDX80 / LQ45 using `strategies/` rules (`breakout_20d`, `pullback_uptrend`) alongside secondary setups (`bull_flag`, `reclaim_ma20`, `oversold`, `oversold_bounce`), attaching Entry/SL/TP/R:R levels ranked by daily turnover. Exports `hits` and lightweight `quotes` to `data/scanner/latest.json`.
6. **Human-in-the-Loop Paper Ledger (`paper_ledger.py`):**
   - Simulates trades with BEI 100-share lots and 0.15% buy / 0.25% sell fees via `/paper`, `/paperbuy`, `/papersell`, `/paperreset`.
   - Stored in Private GitHub Gist (`PAPER_GIST_ID` + `PAPER_GIST_TOKEN`) or Actions Cache fallback (including a 7-day cache eviction warning in Telegram `/paper` status when Gist is not configured). **Never** committed to `main` or `data`.
7. **Read-Only Web Dashboard (`dashboard/app.py`, `dashboard/logic.py`):**
   - Isolated dependencies in `dashboard/requirements.txt` (do not pollute root `requirements.txt`).
   - Password-gated via `st.secrets` (`dashboard_password`), reads cached JSON (`ttl=300`) from `data` branch raw GitHub URLs, never invokes Gemini or triggers runs.
   - Pages: **Market Overview**, **Ticker Analysis** (3-pane Plotly chart, Time Machine, Bull/Bear, tagged news, browser-session Lot calculator slider), and conditional **Paper Ledger** (hidden unless private Gist/path is configured in `st.secrets`).

---

## 2. Dependencies & Security Rules
- **Python Version:** 3.12 (`ci.yml` runs `python -m unittest discover -s tests -v` on every push/PR).
- **Root Packages (`requirements.txt`):** `yfinance`, `pandas`, `pandas-ta`, `feedparser`, `requests`, `google-genai`, `langgraph`, `pydantic`, `numpy`.
- **Dashboard Packages (`dashboard/requirements.txt`):** `streamlit`, `plotly`, `pandas`, `requests`.
- **Cloudflare Worker (`scripts/cloudflare_worker.js`):** Strictly fail-closed — refuses all requests unless both `SECRET_TOKEN` and `ALLOWED_CHAT_ID` are set. Uses a fine-grained GitHub PAT scoped only to this repo with `Actions: Read and write` permission.
- **Public Repo Privacy:** Never commit secrets, `PORTFOLIO_BUDGET_IDR`, `paper_trades.json`, `.cache/`, or `data/` to `main`. Never export personal budget or budget-derived lot counts to the `data` branch.

---

## 3. Language, Formatting & Telegram Delivery
- **User-Facing Output Language:** All Telegram reports and alerts stay in clean **Indonesian**; code, comments, commit messages, documentation, and dashboard UI stay in **English**.
- **IDX Tickers:** Append `.JK` when calling Yahoo Finance (`BBRI.JK`); display clean ticker symbols (`BBRI`) in Telegram and dashboard outputs.
- **Telegram Delivery (`idx_quant.py`):**
  - Chunk messages under `4000` characters (`split_message`) with automatic Markdown-to-plain-text fallback on Telegram HTTP 400 parse errors.
  - When `DASHBOARD_URL` is configured, attach an inline keyboard URL button `"Open full analysis"` **only to the final chunk**. When unset, payloads remain unchanged.

---

## 4. Workflow Trigger Policy
- Automated `schedule:` triggers on `morning_brief.yml` and `price_sentry.yml` were deliberately removed in commits `42167c8` and `5f48fa8`; both currently trigger on `workflow_dispatch` (while preserving internal `--check-market` WIB session guards in `price_sentry.py`).
- `deep_agent.yml`, `scanner.yml`, and `morning_brief.yml` grant `permissions: contents: write` **at the job level only** to publish exported `data/` JSON snapshots via `scripts/publish_data_branch.sh` onto the orphan `data` branch.
