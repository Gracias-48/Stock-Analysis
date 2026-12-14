# IDX Stock Intelligence & Quantitative Multi-Agent System

An AI-powered market intelligence, automated setup scanner, and quantitative risk-management system for the **Indonesia Stock Exchange (IDX / BEI)**, built with Python 3.12, LangGraph, Gemini, and Streamlit. Telegram serves as the command and alert layer, while a read-only Streamlit web dashboard displays structured analyses persisted on a separate `data` branch.

---

## Architecture Overview

```text
  [Telegram Chat] (/analyze, /scan, /paper, /paperbuy, /papersell)
         │  HTTPS POST + X-Telegram-Bot-Api-Secret-Token
         ▼
  [Cloudflare Worker: scripts/cloudflare_worker.js]
    - Fail-closed gate: requires SECRET_TOKEN + ALLOWED_CHAT_ID
    - Dispatches workflows via fine-grained PAT (Actions: Read and write only)
         │
         ▼
  [GitHub Actions Workflows (main branch)]
    ├── deep_agent.yml    ──▶ deep_agent.py (LangGraph 9-node + Time Machine)
    ├── scanner.yml       ──▶ idx_scanner.py (IDX80 / LQ45 liquid setups)
    ├── morning_brief.yml ──▶ morning_brief.py (Macro, flows, news, scanner)
    ├── price_sentry.yml  ──▶ price_sentry.py (Watchlist level & % move sentry)
    ├── paper_trade.yml   ──▶ paper_ledger.py (Human-in-the-loop paper ledger)
    └── ci.yml            ──▶ unittest offline suite on every push / PR
         │
         ├──▶ [Telegram Bot API]
         │      - Indonesian reports (<=4000 chars/chunk)
         │      - Optional "Open full analysis" URL button on final chunk
         │
         ├──▶ [export_state.py] ──▶ [scripts/publish_data_branch.sh]
         │      - Schema v1.0 JSON (budget & lot fields stripped/redacted)
         │      - Published cleanly to orphan `data` branch (main stays clean)
         │            │
         │            ▼ (raw.githubusercontent.com, 5-min TTL cache)
         │      [Streamlit Community Cloud: dashboard/app.py]
         │        - Password-gated read-only MVP (never calls Gemini)
         │        - Market Overview, Ticker Analysis + session Lot slider
         │        - Conditional Paper Ledger page (hidden unless secrets set)
         │
         └──▶ [Private GitHub Gist] (PAPER_GIST_ID + PAPER_GIST_TOKEN)
                - Stores personal paper_trades.json out of public git history
                - Falls back to Actions Cache (~7-day eviction warning in status)
```

---

## Core Modules & Workflows

| Module / Component | File | Trigger | Purpose & Output |
|---|---|---|---|
| **Engine 1: Macro, Scanner & Catalyst Radar** | `morning_brief.py` | `workflow_dispatch` (optional Mon-Fri schedule) | Macro snapshot (`^JKSE`, `IDR=X`, `GC=F`, `CL=F`), 5D vs 20D sector liquidity flows, tagged IDX RSS headlines, and IDX80 setup highlights. |
| **Engine 2: Intraday Price & Volatility Sentry** | `price_sentry.py` | `workflow_dispatch` (optional IDX session schedule) | Monitors `watchlist.json` (`buy_below`, `sell_above`, `stop_loss`, RSI < 30), `pct_move` surges (>= +/-3.5%), and 20D volume confirmation with daily log de-duplication. |
| **Engine 3: Deep Multi-Agent + Strategies** | `deep_agent.py` | `/analyze <TICKER> [BUDGET]` or `workflow_dispatch` | LangGraph pipeline: 4 domain analysts -> Bull vs Bear debate -> deterministic `strategy_node` (`PullbackInUptrend`, `Breakout20D`) -> BEI tick/lot gatekeeper + Gemini explanation/veto -> 10,000x Time Machine -> rule-derived 5-tier rating. |
| **Rule-Based Strategy Library** | `strategies/` | Used by `deep_agent.py`, `idx_scanner.py`, `backtest/` | Deterministic `Strategy` interface (`base.py`), strictly causal vectorized indicators (`levels.py`), `PullbackInUptrend` (`pullback.py`), and `Breakout20D` (`breakout.py`). Zero lookahead and official BEI tick normalization. |
| **Walk-Forward Backtest Engine** | `backtest/` | CLI (`python -m backtest`) | Causal `T`-close signal -> `T+1`-open execution simulator with stop-first, gap-below-stop open fill, BEI ARA/ARB locks, `0.15%`/`0.25%` fees, 100-share lots, 60/40 IS/OOS split, and `.cache/` disk cache. |
| **IDX80 / LQ45 Market Scanner** | `idx_scanner.py` | `/scan [idx80\|lq45]` or `morning_brief.py` | Scans 2Y daily bars using the same `strategies/` rules plus secondary setups (`bull_flag`, `reclaim_ma20`, `oversold`), attaching Entry/SL/TP/R:R levels ranked by daily turnover. |
| **Paper Trading Ledger** | `paper_ledger.py` | `/paper`, `/paperbuy`, `/papersell`, `/paperreset` | Tracks simulated BEI positions (100 shares/lot, 0.15% buy / 0.25% sell fees), R-multiples, and win rate using a Private Gist or Actions Cache fallback. |
| **Shared Quantitative Core** | `idx_quant.py` | Internal library | Official IDX tick sizes (*Fraksi Harga*), lot position sizing, risk gatekeeper, Time Machine (`seed 19`), BEI news tagger, and chunked Telegram delivery with optional dashboard button. |
| **JSON Exporter** | `export_state.py` | Invoked by `deep_agent.py`, `idx_scanner.py`, `morning_brief.py` | Validates schema `1.0`, converts `NaN`/`Inf`/NumPy values safely, strips personal budget/lot data, writes `data/` snapshots, and rebuilds `data/index.json`. |
| **Read-Only Web Dashboard** | `dashboard/app.py` | Streamlit Community Cloud / local | Password-protected Plotly & Streamlit UI with Market Overview, Ticker Analysis + session Lot calculator, and conditional private Paper Ledger. |

---

## Project Structure

```text
Stock-Analysis/
├── .github/workflows/
│   ├── ci.yml                     # Offline unit tests on push / PR (Python 3.12)
│   ├── deep_agent.yml             # Deep analysis + publish JSON to `data` branch
│   ├── scanner.yml                # IDX80/LQ45 scanner + publish JSON to `data` branch
│   ├── morning_brief.yml          # Morning brief + publish JSON to `data` branch
│   ├── price_sentry.yml           # Intraday watchlist & volatility alert sentry
│   └── paper_trade.yml            # Human-in-the-loop paper ledger workflow
├── dashboard/
│   ├── .streamlit/
│   │   └── secrets.toml.example   # Template for Streamlit Cloud & local secrets
│   ├── __init__.py
│   ├── app.py                     # Read-only Streamlit MVP UI
│   ├── logic.py                   # Offline-testable indicators, distance & sizing logic
│   └── requirements.txt           # Isolated dashboard dependencies (Streamlit + Plotly)
├── scripts/
│   ├── cloudflare_worker.js       # Fail-closed Telegram webhook -> GitHub Actions API
│   └── publish_data_branch.sh     # Pushes `data/` safely to orphan `data` branch
├── strategies/
│   ├── __init__.py                # Strategy registry & aliases
│   ├── base.py                    # Strategy ABC, Signal dataclass, IDX normalization
│   ├── levels.py                  # Vectorized causal SMA, ATR, RSI, N-bar swing pivots
│   ├── pullback.py                # PullbackInUptrend strategy & PullbackParams
│   └── breakout.py                # Breakout20D strategy & BreakoutParams
├── backtest/
│   ├── __init__.py
│   ├── __main__.py                # CLI: python -m backtest --strategy ... --universe ...
│   ├── cache.py                   # Gitignored `.cache/` disk cache over Yahoo OHLCV
│   └── engine.py                  # Causal walk-forward simulator, IS/OOS split, sweep
├── tests/
│   └── test_logic.py              # Offline unit test suite (no network required)
├── deep_agent.py                  # Engine 3: LangGraph multi-agent analyzer
├── export_state.py                # Schema v1.0 JSON exporter & budget redactor
├── idx_quant.py                   # IDX ticks, lot sizing, Risk Gate, Time Machine, Telegram
├── idx_scanner.py                 # Broad IDX80 / LQ45 setup scanner
├── morning_brief.py               # Engine 1: Macro, liquidity & news radar
├── paper_ledger.py                # Private-safe simulated trade ledger
├── price_sentry.py                # Engine 2: Threshold & volume surge sentry
├── watchlist.json                 # Watchlist levels monitored by price_sentry.py
├── requirements.txt               # Core Python 3.12+ backend dependencies
└── system_instruction.md          # System architecture & specification
```

---

## Setup, Secrets & Security

### 1. GitHub Repository Secrets & Variables
Open **Settings -> Secrets and variables -> Actions** in your GitHub repository:

**Repository Secrets:**
| Secret Name | Required? | Description |
|---|---|---|
| `BOT_TOKEN` | Yes | Telegram bot token from `@BotFather`. |
| `CHAT_ID` | Yes | Your personal Telegram chat ID. |
| `GEMINI_API_KEY` | Yes | Google Gemini API key. |
| `PORTFOLIO_BUDGET_IDR` | Optional | Personal reference capital (e.g. `50000000`). Defaults to generic `100000000` benchmark if unset; never exported to the `data` branch. |
| `PAPER_GIST_ID` | Optional | **Secret/Private GitHub Gist** ID containing `paper_trades.json` (initial content `{}`). If unset, `paper_trade.yml` falls back to Actions Cache (~7-day retention warning shown in `/paper`). |
| `PAPER_GIST_TOKEN` | Optional | Fine-grained or classic token with `gist` scope for reading/writing the private paper-ledger Gist. |

**Repository Variables (Settings -> Variables):**
| Variable Name | Default | Description |
|---|---|---|
| `GEMINI_MODEL` | `gemini-4-hydrogen` | Primary Gemini model name. |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.8-flash` | Automatic fallback Gemini model name. |
| `MAX_RISK_PCT` | `1.0` | Max risk per trade (% of capital) for Telegram lot sizing. |
| `DASHBOARD_URL` | *(empty)* | Base URL of your deployed Streamlit app (e.g. `https://your-app.streamlit.app`). When set, `/analyze` and `/scan` attach an **"Open full analysis"** inline URL button on the last Telegram chunk. |

### 2. Cloudflare Worker (Fail-Closed Mode)
Deploy [scripts/cloudflare_worker.js](scripts/cloudflare_worker.js) to Cloudflare Workers with these environment **Secrets / Variables**:
- `BOT_TOKEN`: Telegram bot token.
- `GITHUB_PAT`: **Fine-grained Personal Access Token** scoped **only** to this repository with **only** permission **`Actions: Read and write`** (do not grant `Contents: write` to the worker).
- `GITHUB_REPO`: `"<owner>/<repo>"` (for example `"Gracias-48/Stock-Analysis"`).
- `GITHUB_REF`: Branch name (default `"main"`).
- `ALLOWED_CHAT_ID`: **Required** — your Telegram numeric chat ID.
- `SECRET_TOKEN`: **Required** — random secret string registered via Telegram `setWebhook` (`secret_token` parameter), verified against `X-Telegram-Bot-Api-Secret-Token`.

> **Fail-closed guarantee:** Requests are rejected with HTTP `403` whenever `ALLOWED_CHAT_ID` or `SECRET_TOKEN` is missing, when the secret header does not match, or when a message comes from any other chat ID. Non-`POST` requests return HTTP `405`.

### 3. Workflow Schedules Note
Currently `morning_brief.yml` and `price_sentry.yml` run via `workflow_dispatch` only — automated `schedule:` cron triggers were intentionally removed in repository history (commits `42167c8` and `5f48fa8`). To re-enable scheduled runs later, add `schedule:` blocks under `on:` in those files:
- `morning_brief.yml` (08:25 WIB / 01:25 UTC Mon-Fri): `- cron: "25 1 * * 1-5"`
- `price_sentry.yml` (every 15 min during IDX sessions 09:00-12:00 & 13:30-15:49 WIB / 02:00-09:59 UTC Mon-Fri): `- cron: "*/15 2-9 * * 1-5"` (exact IDX session breaks are gated inside `price_sentry.py`).

### 4. Telegram Bot Commands
- `/analyze BBRI` or `/analyze BBRI 50jt` — Run 9-node deep analysis + Time Machine + BEI lot sizing.
- `/scan` or `/scan lq45` — Run rule-based setup scanner across liquid IDX stocks.
- `/paper` — Show simulated portfolio equity, open mark-to-market positions, and win rate.
- `/paperbuy BBRI 2910 10 2750 3450` — Record a simulated buy (`10 lot @ Rp 2,910`, SL `2,750`, TP `3,450`).
- `/papersell BBRI 3250` (or `/papersell BBRI`) — Close simulated position and compute net PnL & R-multiple.
- `/paperreset 100jt` — Reset paper ledger capital.

---

## How the Orphan `data` Branch Works

1. When `deep_agent.yml`, `scanner.yml`, or `morning_brief.yml` runs (with `dry_run: false`), the Python engine writes schema-validated JSON (`schema_version = "1.0"`) under gitignored `data/`:
   - `data/analyses/<TICKER>/<YYYY-MM-DD_HHMM>.json` and `data/analyses/<TICKER>/latest.json`
   - `data/scanner/<YYYY-MM-DD_HHMM>.json` and `data/scanner/latest.json`
   - `data/morning_brief/<YYYY-MM-DD_HHMM>.json` and `data/morning_brief/latest.json`
   - `data/index.json` (ticker summary, ratings, latest dates, and public `watchlist.json` thresholds)
2. **Privacy guarantees in `export_state.py` & `scripts/publish_data_branch.sh`:**
   - All `budget_input`, `budget_idr`, `max_risk_idr`, `lots`, `shares`, and `Rp ...` budget loss amounts are stripped or redacted before writing JSON.
   - `NaN`, `Inf`, and NumPy/Pandas scalar types are normalized so every file is strict RFC 8259 JSON.
   - `scripts/publish_data_branch.sh` deletes any accidental `*paper_trades*`, `*.local.json`, or `.env*` files, merges the exported JSON into an isolated orphan `data` branch using only the job-scoped `GITHUB_TOKEN` (`permissions: contents: write`), rebuilds `data/index.json` across all accumulated tickers, and pushes to `origin/data` with rebase retry on concurrent runs. `main` history stays clean.

---

## Deploying the Dashboard on Streamlit Community Cloud

1. Push your updated `main` branch and trigger at least one non-dry-run workflow (`Morning Brief`, `IDX Market Scanner`, or `Deep Multi-Agent Stock Analysis`) so the orphan `data` branch is created on GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **Create app**.
3. Configure deployment settings:
   - **Repository:** `Gracias-48/Stock-Analysis`
   - **Branch:** `main`
   - **Main file path:** `dashboard/app.py` (Streamlit Cloud automatically picks up `dashboard/requirements.txt`, keeping root `requirements.txt` untouched)
   - **Python version:** `3.12`
4. Under **Advanced settings -> Secrets**, paste and customize from `dashboard/.streamlit/secrets.toml.example`:
   ```toml
   dashboard_password = "your-strong-dashboard-password"
   data_base_url = "https://raw.githubusercontent.com/Gracias-48/Stock-Analysis/data/data"

   # Optional: enable private Paper Ledger page (leave omitted to hide the page)
   # paper_gist_id = "your-private-gist-id"
   # paper_gist_token = "github-pat-with-gist-scope"
   ```
5. Deploy the app, copy its `https://<your-app>.streamlit.app` URL, and save it as a GitHub Repository Variable named **`DASHBOARD_URL`** (**Settings -> Secrets and variables -> Actions -> Variables**) so `/analyze` and `/scan` Telegram reports include the **"Open full analysis"** button.

---

## Deterministic Strategy Layer, Gemini Role & Backtesting

### Strategy Engine & Constrained LLM Role
- **Zero LLM-Invented Levels:** Entry ranges, Stop Loss (`SL`), and Take Profit (`TP`) levels in both `deep_agent.py` and `idx_scanner.py` come **strictly** from deterministic rule modules in `strategies/` normalized through `idx_quant.validate_and_normalize_plan`.
- **Two Built-In Strategies (`strategies/`):**
  1. `PullbackInUptrend` (`strategies/pullback.py`): `Close > SMA50 > SMA200` with positive `SMA50` slope, controlled pullback near `SMA20/SMA50` within configurable ATR tolerance, `RSI(14)` inside `40–55`, and contracting pullback volume; SL below recent confirmed swing low `- 0.5*ATR`; target at prior swing high or `2R` (whichever comes first); `10`-day time stop.
  2. `Breakout20D` (`strategies/breakout.py`): `Close > prior 20D high` and `Close > SMA200` with `volume >= 1.5x` 20D average, rejecting over-extended moves (`> 1.0*ATR` above breakout); stop from `1.5*ATR` / base low; `2R` / `3R` targets with optional ATR trailing stop; `15`-day time stop.
- **No-Setup Discipline:** When no registered strategy fires on valid OHLCV data, `deep_agent.py` emits `"Tidak ada setup aktif"`, skips Monte Carlo Time Machine sizing, sets Risk Gatekeeper to `BLOCK` (`0` lots), and locks the Portfolio Manager rating to `HOLD` (showing nearest trigger hints when available).
- **Gemini's Role:** Gemini explains the active setup, extracts catalyst/risk summaries, and sets a news/risk `veto` (`true`/`false`) for hazards such as `UMA/SUSPENSI`, PKPU, dilutive rights issues, or severe earnings deterioration. Gemini **never** edits price levels; Portfolio Manager ratings are derived deterministically from setup presence, Risk Gate status, backtest expectancy, and news veto, with Gemini writing only `strategic_summary`.

### Running Walk-Forward Backtests
```powershell
# Run untuned PullbackInUptrend walk-forward backtest across IDX80 (60% IS / 40% OOS)
.\.venv\Scripts\python.exe -m backtest --strategy pullback --universe idx80

# Run untuned Breakout20D walk-forward backtest across IDX80
.\.venv\Scripts\python.exe -m backtest --strategy breakout --universe idx80

# Run both strategies together on LQ45, or run In-Sample parameter sweep (marked is_tuned=True)
.\.venv\Scripts\python.exe -m backtest --strategy all --universe lq45
.\.venv\Scripts\python.exe -m backtest --strategy breakout --universe idx80 --sweep
```
- **Execution Assumptions:** Signals computed on day `T` close enter at day `T+1` open **only** if `Open <= entry_high` and the stock is not ARA/ARB locked. Stop-first intrabar tie-breaking, gap-below-stop open fills, ARB forced-exit deferrals, `0.15%` buy / `0.25%` sell fees, `1`-tick default slippage, and `100`-share lots are enforced throughout.
- **Outputs & Cache:** Downloads are cached locally under gitignored `.cache/backtest_ohlcv/`. Reports print In-Sample vs Out-of-Sample Markdown summaries and save JSON files to `data/backtests/<strategy>_<YYYY-MM-DD>.json`. Sample sizes `< 30` trades emit an explicit low-sample warning.

### How to Add a New Strategy
1. Create `strategies/<my_strategy>.py` defining a `@dataclass(frozen=True)` parameter config (all thresholds parameterized — no magic numbers inside evaluation logic) and a subclass of `strategies.base.Strategy`.
2. Implement `prepare_indicators(df)` using causal vectorized helpers from `strategies.levels` (`compute_sma`, `compute_atr`, `compute_rsi`, `swing_highs`, `swing_lows`, `volume_ratio`) — never reference bars `> idx`.
3. Implement `evaluate_at(prepared_df, idx) -> Signal | None`, returning normalized levels via `build_normalized_signal(...)` with Indonesian `rationale` bullets, `invalidation`, and `max_holding_days`.
4. Register the strategy class in `STRATEGY_REGISTRY` (and optional CLI alias in `STRATEGY_ALIASES`) inside [strategies/__init__.py](strategies/__init__.py) — `deep_agent.py`, `idx_scanner.py`, and `python -m backtest` pick it up automatically.
5. Add offline synthetic OHLCV unit tests in [tests/test_logic.py](tests/test_logic.py) verifying trigger, filter rejection, exact BEI tick rounding, and zero lookahead.

---

## Local Testing & Development

```powershell
# 1. Run full offline unit test suite (root + dashboard logic, no network needed)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 2. Dry-run Deep Agent & verify local data/ export
$env:DRY_RUN = "1"; .\.venv\Scripts\python.exe deep_agent.py BBRI --budget 50jt

# 3. Dry-run IDX Scanner & Morning Brief
$env:DRY_RUN = "1"; .\.venv\Scripts\python.exe idx_scanner.py
$env:DRY_RUN = "1"; .\.venv\Scripts\python.exe morning_brief.py

# 4. Run Streamlit dashboard locally (install dashboard/requirements.txt in a local env first)
# streamlit run dashboard/app.py
```

---

## Risk & Data Disclaimer

- **Not financial advice:** All ratings, AI debates, scanner hits, and Time Machine outputs are for informational and educational decision-support only.
- **Unofficial & delayed data:** Market prices and fundamentals come from unofficial, delayed Yahoo Finance feeds. Always verify live bid/offer depth and corporate actions with your broker before placing orders.
- **Stop Loss is not guaranteed:** Fast gap-downs / Auto Reject Bawah (ARB) on IDX can cause actual fills worse than planned Stop Loss levels.
