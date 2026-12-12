# IDX Stock Intelligence & Quantitative Multi-Agent System

Sistem intelijen, pemindai pasar, dan penasihat risiko saham Bursa Efek Indonesia (BEI / IDX) berbasis AI dengan arsitektur **Triple-Engine Multi-Agent + Quantitative Guardrails**. Proyek ini memadukan arsitektur multi-agen **TauricResearch/TradingAgents** dengan disiplin kuantitatif dan validasi risiko dari **Jakeschincariol/day-trader-skill** yang diadaptasi penuh ke aturan BEI (Fraksi Harga, Lot 100 lembar, *fee* transaksi, dan sesi jam bursa WIB).

---

## 🏛️ Arsitektur Sistem

| Mesin / Modul | File | Pemicu | Fokus & Output |
|---|---|---|---|
| **Engine 1: Macro, Scanner & Catalyst Radar** | `morning_brief.py` | Manual / Schedule (Pra-Pembukaan BEI) | 🌅 Kondisi IHSG (`^JKSE`), USD/IDR (`IDR=X`), Emas (`GC=F`), Minyak (`CL=F`), arus likuiditas sektoral, berita RSS bertag katalis BEI, dan setup hasil **IDX80 Scanner**. |
| **Engine 2: Intraday Price & Volatility Sentry** | `price_sentry.py` | Manual / Schedule (Sesi BEI) | 🚨 Pemantau level `watchlist.json` (`buy_below`, `sell_above`, `stop_loss`, RSI < 30), alert volatilitas `pct_move` (≥ ±3,5%), serta konteks konfirmasi volume 20H dengan de-duplikasi harian. |
| **Engine 3: Deep Multi-Agent + Time Machine** | `deep_agent.py` | On-Demand (`/analyze <TICKER> [MODAL]` / `workflow_dispatch`) | 🔬 LangGraph 9-node pipeline: 4 Analis Domain, Debat Bull vs Bear, **Fraksi Harga BEI + Lot Gatekeeper**, **IDX Swing Time Machine (10.000x simulasi + backtest)**, dan Keputusan 5-Tier Portfolio Manager. |
| **Broad Market Setup Scanner** | `idx_scanner.py` | `/scan` atau dipanggil `morning_brief.py` | 📡 Memindai ~80 emiten likuid IDX80/LQ45 untuk aturan `breakout_20d`, `bull_flag`, `reclaim_ma20`, `oversold`, dan `oversold_bounce` (disortir nilai transaksi). |
| **Human-in-the-Loop Paper Ledger** | `paper_ledger.py` | `/paper`, `/paperbuy`, `/papersell` | 💼 Mencatat simulasi posisi 100% atas persetujuan eksplisit user (termasuk *fee* BEI, R-multiple, & *win-rate*) melalui **Private GitHub Gist** atau `paper_trades.json` lokal ter-gitignore. |
| **Shared Quantitative Core** | `idx_quant.py` | Pustaka internal seluruh mesin | 🧮 Aturan Fraksi Harga BEI, Position Sizer Lot (100 lbr), Gatekeeper `PASS`/`BLOCK`, Swing Time Machine Monte Carlo (`seed 19`), & Tagger Berita BEI. |

---

## 🔬 Engine 3: LangGraph Pipeline + Time Machine (`deep_agent.py`)

```
       [START]
          │
          ▼
   1. Technical Analyst     ───▶ SMA(20/50/200), EMA(10), RSI(14), MACD, ATR(14), 52W Range (2Y OHLC)
          │
          ▼
   2. Fundamentals Analyst  ───▶ P/E, PBV (Normalisasi Kurs USD/IDR), ROE, DER, Div Yield, Growth
          │
          ▼
   3. News Analyst          ───▶ Google News RSS + Tag Katalis BEI ([UMA/DIVIDEN/BUYBACK/LABA]) + Flag Move ≥3%
          │
          ▼
   4. Volume & Flow         ───▶ Volume Anomaly Ratio vs 20D MA & Diagnosa Akumulasi/Distribusi
          │
          ▼
   5. Researcher Debate     ───▶ 🐂 Bull Researcher vs 🐻 Bear Researcher
          │
          ▼
   6. Trader Proposal       ───▶ Pydantic Plan + Validasi Fraksi BEI + Lot Sizing + Risk Gate (PASS/BLOCK)
          │
          ▼
   7. IDX Time Machine      ───▶ 10.000x Monte Carlo Bootstrap (15H, stop-first) + Backtest Historis 2Y
          │
          ▼
   8. Portfolio Manager     ───▶ 5-Tier Rating (BUY / OVERWEIGHT / HOLD / UNDERWEIGHT / SELL)
          │
          ▼
   9. Executive Delivery    ───▶ Laporan terformat rapi ke Telegram (<4000 karakter per pesan)
          │
          ▼
        [END]
```

---

## 📂 Struktur Proyek

```
Stock-Analysis/
├── .github/workflows/
│   ├── morning_brief.yml        # Workflow Engine 1
│   ├── price_sentry.yml         # Workflow Engine 2
│   ├── deep_agent.yml           # Workflow Engine 3 (ticker & optional budget input)
│   ├── scanner.yml              # Workflow IDX80/LQ45 Market Scanner (/scan)
│   └── paper_trade.yml          # Workflow Paper Trading Ledger (/paper, /paperbuy, /papersell)
├── scripts/
│   └── cloudflare_worker.js     # Webhook Telegram -> GitHub Actions REST API
├── tests/
│   └── test_logic.py            # Offline unit test suite
├── idx_quant.py                 # Fraksi Harga BEI, Lot Sizing, Risk Gate, Time Machine, News Tags
├── idx_scanner.py               # Broad IDX80 / LQ45 Setup Scanner
├── paper_ledger.py              # Private-safe Human-in-the-Loop Paper Trade Ledger
├── deep_agent.py                # Engine 3: LangGraph Multi-Agent + Time Machine
├── morning_brief.py             # Engine 1: Macro, Sector Liquidity, News Tags & Scanner Brief
├── price_sentry.py              # Engine 2: Watchlist Threshold, % Move & Volume Alert Sentry
├── watchlist.json               # Daftar pantau saham untuk Price Sentry
├── requirements.txt             # Dependensi Python 3.12+
└── system_instruction.md        # Arsitektur & aturan sistem AI
```

---

## ⚙️ Panduan Setup & Privasi Repo Publik

### 1. GitHub Secrets & Variables
Buka **Settings → Secrets and variables → Actions** pada repositori Anda:

**Repository Secrets:**
| Nama Secret | Wajib? | Deskripsi |
|---|---|---|
| `BOT_TOKEN` | Wajib | Token bot Telegram dari `@BotFather` |
| `CHAT_ID` | Wajib | Telegram Chat ID tujuan laporan |
| `GEMINI_API_KEY` | Wajib | API Key Google Gemini |
| `PORTFOLIO_BUDGET_IDR` | Opsional | Modal acuan pribadi (contoh: `50000000`). Jika kosong, sistem memakai benchmark generik `Rp 100.000.000` atau input manual di Telegram (`/analyze BBRI 50jt`) agar nominal modal Anda tetap privat. |
| `PAPER_GIST_ID` | Opsional | ID **Private/Secret GitHub Gist** berisi file `paper_trades.json` (isi awal `{}`) agar catatan *paper trade* aman dan tidak pernah masuk ke riwayat git repo publik. |
| `PAPER_GIST_TOKEN` | Opsional | GitHub PAT dengan izin `gist` untuk membaca/menulis Private Gist tersebut (otomatis fallback ke Actions Cache jika belum diisi). |

**Repository Variables (Opsional):**
| Nama Variable | Default | Keterangan |
|---|---|---|
| `GEMINI_MODEL` | `gemini-4-hydrogen` | Model AI primer |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.8-flash` | Model AI fallback |
| `MAX_RISK_PCT` | `1.0` | Batas maksimal risiko rugi per transaksi (% dari modal) |

### 2. Perintah Telegram & Keamanan Cloudflare Worker (`scripts/cloudflare_worker.js`)
Perbarui skrip Worker Anda dengan [scripts/cloudflare_worker.js](scripts/cloudflare_worker.js). Worker sekarang menerapkan mode **fail-closed**: semua request ditolak (`403`) kecuali `ALLOWED_CHAT_ID` dan `SECRET_TOKEN` (cocok dengan `X-Telegram-Bot-Api-Secret-Token`) keduanya terkonfigurasi di Cloudflare Worker Secrets. Untuk `GITHUB_PAT`, gunakan **Fine-grained Personal Access Token** yang hanya diberi akses ke repositori ini dengan izin **`Actions: Read and write`** saja.

Perintah yang didukung:
- `/analyze BBRI` atau `/analyze BBRI 50jt` — Deep-dive 9 node + Time Machine + Lot Sizing BEI.
- `/scan` atau `/scan lq45` — Pindai breakout 20H, bull flag, reclaim SMA20 & oversold bounce pada pasar BEI.
- `/paper` — Cek ekuitas simulasi, harga mark-to-market posisi terbuka, peringatan SL/TP, dan *win-rate*.
- `/paperbuy BBRI 2910 10 2750 3450` — Catat simulasi beli `10 lot @ Rp 2.910` (SL `2.750`, TP `3.450`).
- `/papersell BBRI 3250` (atau `/papersell BBRI` memakai harga terakhir) — Tutup posisi & hitung net PnL + R-multiple.
- `/paperreset 100jt` — Reset saldo awal Paper Ledger.

---

## 🧪 Pengujian Manual & Lokal

```powershell
# 1. Jalankan seluruh unit test offline
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 2. Uji Deep Agent + Time Machine + Custom Budget (Dry Run)
$env:DRY_RUN = "1"; .\.venv\Scripts\python.exe deep_agent.py BBRI --budget 50jt

# 3. Uji IDX80 Market Scanner (Dry Run)
$env:DRY_RUN = "1"; .\.venv\Scripts\python.exe idx_scanner.py

# 4. Uji Morning Brief & Price Sentry (Dry Run)
$env:DRY_RUN = "1"; .\.venv\Scripts\python.exe morning_brief.py
$env:DRY_RUN = "1"; $env:FORCE_RUN = "1"; .\.venv\Scripts\python.exe price_sentry.py

# 5. Uji Paper Ledger lokal (tersimpan ke paper_trades.json ter-gitignore)
.\.venv\Scripts\python.exe paper_ledger.py --dry-run reset 50jt
.\.venv\Scripts\python.exe paper_ledger.py --dry-run buy BBRI 2910 5 --stop 2750 --target 3450
.\.venv\Scripts\python.exe paper_ledger.py --dry-run status
```

---

## 🛡️ Catatan Risiko & Ketahanan Sistem
- **Stop Loss adalah Rencana, Bukan Jaminan:** Pada pasar cepat atau pembukaan *gap down* / ARB beruntun di BEI, harga eksekusi aktual dapat bergeser melewati level Stop Loss. Time Machine menggunakan asumsi konservatif *stop-first* pada setiap bar historis namun tetap bukan jaminan prediksi masa depan.
- **Data Yahoo Finance Bersifat Unofficial & Delayed:** Bar harian dan indeks `.JK` ditujukan untuk analisis *swing* dan pemindaian aturan objektif; selalu konfirmasi harga *bid/offer* di aplikasi sekuritas Anda sebelum memasukkan order.
- **Privasi Repo Publik:** `paper_trades.json`, `*.local.json`, dan `daily_alerts.log` masuk ke `.gitignore` agar data sensitif tidak pernah ter-commit secara tidak sengaja.
