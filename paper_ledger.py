#!/usr/bin/env python3
"""
paper_ledger.py - Private-Safe Human-in-the-Loop Paper Trading Ledger for IDX.

Tracks simulated IDX equity trades (1 lot = 100 shares, 0.15% buy / 0.25% sell fees),
unrealized & realized PnL, R-multiples, and win rate. Never executes a trade on its own;
positions only open/close on explicit user commands (`/paperbuy`, `/papersell`).

Storage priority:
1. Private GitHub Gist (`PAPER_GIST_ID` + `PAPER_GIST_TOKEN` or `GITHUB_PAT`) when set
   — keeps personal portfolio data completely out of the public git repository.
2. Local gitignored JSON (`paper_trades.json`) for local execution & unit testing.

Usage:
  python paper_ledger.py status
  python paper_ledger.py buy BBRI 2910 10 --stop 2750 --target 3450
  python paper_ledger.py sell BBRI 3250
  python paper_ledger.py reset 100jt
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import requests

from idx_quant import (
    DEFAULT_BUDGET_IDR,
    HTTP_TIMEOUT,
    is_num,
    parse_budget_str,
    send_telegram,
    snap_to_idx_tick,
)

WIB = timezone(timedelta(hours=7), name="WIB")
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_LEDGER_PATH = BASE_DIR / "paper_trades.json"
GIST_FILENAME = "paper_trades.json"

BUY_FEE_RATE = 0.0015   # 0.15%
SELL_FEE_RATE = 0.0025  # 0.25%

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("paper_ledger")


class LedgerError(Exception):
    pass


def new_empty_ledger(starting_capital_idr: float | None = None) -> dict[str, Any]:
    cap = starting_capital_idr or parse_budget_str(os.getenv("PORTFOLIO_BUDGET_IDR")) or DEFAULT_BUDGET_IDR
    now_iso = datetime.now(WIB).strftime("%Y-%m-%d %H:%M WIB")
    return {
        "starting_capital_idr": float(cap),
        "cash_idr": float(cap),
        "updated_at": now_iso,
        "positions": {},
        "closed_trades": [],
    }


def _gist_credentials() -> tuple[str, str]:
    gist_id = os.getenv("PAPER_GIST_ID", "").strip()
    token = (os.getenv("PAPER_GIST_TOKEN") or os.getenv("GITHUB_PAT") or "").strip()
    return gist_id, token


def is_using_actions_cache_fallback(
    gist_id: str | None = None,
    gist_token: str | None = None,
    actions_cache_env: str | None = None,
) -> bool:
    """Return True when the ledger is running in GitHub Actions without Private Gist storage."""
    gid = gist_id if gist_id is not None else _gist_credentials()[0]
    tok = gist_token if gist_token is not None else _gist_credentials()[1]
    if gid and tok:
        return False
    flag = (
        actions_cache_env
        if actions_cache_env is not None
        else (os.getenv("PAPER_ACTIONS_CACHE") or os.getenv("GITHUB_ACTIONS") or "")
    ).strip().lower()
    return flag in {"1", "true", "yes"}


def load_ledger(local_path: Path = DEFAULT_LEDGER_PATH,
                gist_id: str | None = None,
                gist_token: str | None = None) -> dict[str, Any]:
    gid = gist_id if gist_id is not None else _gist_credentials()[0]
    tok = gist_token if gist_token is not None else _gist_credentials()[1]

    if gid and tok:
        url = f"https://api.github.com/gists/{gid}"
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {tok}",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        resp = requests.get(url, headers=headers, timeout=HTTP_TIMEOUT)
        if not resp.ok:
            raise LedgerError(f"Gagal membaca Private Gist ({resp.status_code}): {resp.text[:150]}")
        files = resp.json().get("files", {})
        file_obj = files.get(GIST_FILENAME) or (next(iter(files.values())) if files else None)
        if file_obj and file_obj.get("content"):
            raw = file_obj["content"].strip()
            if raw and raw != "{}":
                data = json.loads(raw)
                if isinstance(data, dict) and "cash_idr" in data:
                    return data
        return new_empty_ledger()

    if local_path.exists():
        try:
            raw = local_path.read_text(encoding="utf-8").strip()
            if raw and raw != "{}":
                data = json.loads(raw)
                if isinstance(data, dict) and "cash_idr" in data:
                    return data
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Could not parse local %s (%s); starting fresh.", local_path, exc)

    return new_empty_ledger()


def save_ledger(ledger: dict[str, Any],
                local_path: Path = DEFAULT_LEDGER_PATH,
                gist_id: str | None = None,
                gist_token: str | None = None) -> str:
    ledger["updated_at"] = datetime.now(WIB).strftime("%Y-%m-%d %H:%M WIB")
    payload_str = json.dumps(ledger, indent=2, ensure_ascii=False)

    gid = gist_id if gist_id is not None else _gist_credentials()[0]
    tok = gist_token if gist_token is not None else _gist_credentials()[1]

    if gid and tok:
        url = f"https://api.github.com/gists/{gid}"
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {tok}",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        body = {"files": {GIST_FILENAME: {"content": payload_str}}}
        resp = requests.patch(url, headers=headers, json=body, timeout=HTTP_TIMEOUT)
        if not resp.ok:
            raise LedgerError(f"Gagal menyimpan ke Private Gist ({resp.status_code}): {resp.text[:150]}")
        return "Private GitHub Gist"

    local_path.write_text(payload_str, encoding="utf-8")
    return str(local_path.name)


def buy_paper(
    ledger: dict[str, Any],
    ticker: str,
    entry_price: float,
    lots: int,
    stop_loss: float | None = None,
    target_price: float | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    sym = ticker.strip().upper().removesuffix(".JK")
    if not sym:
        raise LedgerError("Kode saham tidak valid.")
    if lots < 1:
        raise LedgerError("Jumlah lot minimal adalah 1 lot (100 lembar).")
    if not is_num(entry_price) or entry_price <= 0:
        raise LedgerError("Harga beli harus lebih besar dari 0.")

    price = snap_to_idx_tick(float(entry_price), "nearest")
    sl = snap_to_idx_tick(float(stop_loss), "floor") if is_num(stop_loss) and float(stop_loss) > 0 else None
    tp = snap_to_idx_tick(float(target_price), "nearest") if is_num(target_price) and float(target_price) > 0 else None

    if sl is not None and sl >= price:
        raise LedgerError(f"Stop Loss (Rp {sl:,.0f}) harus lebih rendah dari harga beli (Rp {price:,.0f}).")
    if tp is not None and tp <= price:
        raise LedgerError(f"Target Profit (Rp {tp:,.0f}) harus lebih tinggi dari harga beli (Rp {price:,.0f}).")

    shares = int(lots) * 100
    gross = price * shares
    fee = round(gross * BUY_FEE_RATE, 2)
    total_cost = round(gross + fee, 2)

    cash = float(ledger.get("cash_idr", 0.0))
    if cash < total_cost:
        raise LedgerError(
            f"Saldo kas paper tidak cukup. Butuh Rp {total_cost:,.0f}, tersedia Rp {cash:,.0f}."
        )

    dt_str = (now or datetime.now(WIB)).strftime("%Y-%m-%d")
    positions = ledger.setdefault("positions", {})
    existing = positions.get(sym)

    if existing:
        old_shares = int(existing["lots"]) * 100
        new_shares = old_shares + shares
        new_total_cost = float(existing["total_cost_idr"]) + total_cost
        avg_entry = round((float(existing["avg_entry"]) * old_shares + gross) / new_shares, 2)
        final_sl = sl if sl is not None else existing.get("stop_loss")
        final_tp = tp if tp is not None else existing.get("target_price")
        risk_per_share = round(avg_entry - final_sl, 2) if is_num(final_sl) and avg_entry > float(final_sl) else None
        positions[sym] = {
            "ticker": sym,
            "lots": int(existing["lots"]) + int(lots),
            "avg_entry": avg_entry,
            "total_cost_idr": round(new_total_cost, 2),
            "stop_loss": final_sl,
            "target_price": final_tp,
            "risk_per_share": risk_per_share,
            "opened_at": existing.get("opened_at", dt_str),
        }
    else:
        risk_per_share = round(price - sl, 2) if is_num(sl) else None
        positions[sym] = {
            "ticker": sym,
            "lots": int(lots),
            "avg_entry": price,
            "total_cost_idr": total_cost,
            "stop_loss": sl,
            "target_price": tp,
            "risk_per_share": risk_per_share,
            "opened_at": dt_str,
        }

    ledger["cash_idr"] = round(cash - total_cost, 2)
    return {
        "ticker": sym,
        "lots": lots,
        "price": price,
        "fee": fee,
        "total_cost": total_cost,
        "position": positions[sym],
        "cash_remaining": ledger["cash_idr"],
    }


def sell_paper(
    ledger: dict[str, Any],
    ticker: str,
    exit_price: float,
    lots: int | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    sym = ticker.strip().upper().removesuffix(".JK")
    positions = ledger.get("positions", {})
    if sym not in positions:
        raise LedgerError(f"Tidak ada posisi paper terbuka untuk {sym}.")

    pos = positions[sym]
    held_lots = int(pos["lots"])
    sell_lots = int(lots) if lots is not None else held_lots
    if sell_lots < 1 or sell_lots > held_lots:
        raise LedgerError(f"Jumlah lot jual tidak valid (dimiliki: {held_lots} lot).")
    if not is_num(exit_price) or exit_price <= 0:
        raise LedgerError("Harga jual harus lebih besar dari 0.")

    price = snap_to_idx_tick(float(exit_price), "nearest")
    shares = sell_lots * 100
    gross = price * shares
    fee = round(gross * SELL_FEE_RATE, 2)
    net_proceeds = round(gross - fee, 2)

    frac = sell_lots / held_lots
    cost_basis = round(float(pos["total_cost_idr"]) * frac, 2)
    net_pnl = round(net_proceeds - cost_basis, 2)
    pnl_pct = round((net_pnl / cost_basis) * 100.0, 2) if cost_basis > 0 else 0.0

    rps = pos.get("risk_per_share")
    r_multiple = round((price - float(pos["avg_entry"])) / float(rps), 2) if is_num(rps) and float(rps) > 0 else None

    dt_str = (now or datetime.now(WIB)).strftime("%Y-%m-%d")
    trade_record = {
        "ticker": sym,
        "lots": sell_lots,
        "avg_entry": float(pos["avg_entry"]),
        "exit_price": price,
        "opened_at": pos.get("opened_at", dt_str),
        "closed_at": dt_str,
        "net_pnl_idr": net_pnl,
        "pnl_pct": pnl_pct,
        "r_multiple": r_multiple,
    }
    ledger.setdefault("closed_trades", []).append(trade_record)
    ledger["cash_idr"] = round(float(ledger.get("cash_idr", 0.0)) + net_proceeds, 2)

    if sell_lots == held_lots:
        del positions[sym]
    else:
        pos["lots"] = held_lots - sell_lots
        pos["total_cost_idr"] = round(float(pos["total_cost_idr"]) - cost_basis, 2)

    return {
        "trade": trade_record,
        "net_proceeds": net_proceeds,
        "fee": fee,
        "cash_remaining": ledger["cash_idr"],
    }


def fetch_latest_idx_quote(ticker: str) -> dict[str, Any] | None:
    """Fetch latest daily bar (Close, High, Low) for an IDX ticker via yfinance."""
    import yfinance as yf

    sym_jk = f"{ticker.strip().upper().removesuffix('.JK')}.JK"
    try:
        df = yf.Ticker(sym_jk).history(period="5d", interval="1d", auto_adjust=False, actions=False)
        if df is None or df.empty or "Close" not in df.columns:
            return None
        df = df.dropna(subset=["Close"])
        if df.empty:
            return None
        row = df.iloc[-1]
        return {
            "close": float(row["Close"]),
            "high": float(row.get("High", row["Close"])),
            "low": float(row.get("Low", row["Close"])),
            "date": df.index[-1].strftime("%Y-%m-%d"),
        }
    except Exception as exc:  # noqa: BLE001
        log.warning("Quote fetch failed for %s: %s", sym_jk, exc)
        return None


def evaluate_ledger_status(
    ledger: dict[str, Any],
    quote_fn: Callable[[str], dict[str, Any] | None] = fetch_latest_idx_quote,
) -> dict[str, Any]:
    """Compute mark-to-market open equity, SL/TP breach reminders, and historical win-rate."""
    cash = float(ledger.get("cash_idr", 0.0))
    starting = float(ledger.get("starting_capital_idr", DEFAULT_BUDGET_IDR))
    positions = ledger.get("positions", {})
    closed = ledger.get("closed_trades", [])

    open_rows: list[dict[str, Any]] = []
    total_market_val = 0.0
    total_open_cost = 0.0

    for sym, pos in sorted(positions.items()):
        lots = int(pos["lots"])
        shares = lots * 100
        avg_entry = float(pos["avg_entry"])
        cost_idr = float(pos["total_cost_idr"])
        total_open_cost += cost_idr

        q = quote_fn(sym)
        last_price = q["close"] if q and is_num(q.get("close")) else avg_entry
        day_low = q["low"] if q and is_num(q.get("low")) else last_price
        day_high = q["high"] if q and is_num(q.get("high")) else last_price

        net_mv = round((last_price * shares) * (1.0 - SELL_FEE_RATE), 2)
        total_market_val += net_mv
        unreal_pnl = round(net_mv - cost_idr, 2)
        unreal_pct = round((unreal_pnl / cost_idr) * 100.0, 2) if cost_idr > 0 else 0.0

        rps = pos.get("risk_per_share")
        unr_r = round((last_price - avg_entry) / float(rps), 2) if is_num(rps) and float(rps) > 0 else None

        sl = pos.get("stop_loss")
        tp = pos.get("target_price")
        status_note = ""
        if is_num(sl) and day_low <= float(sl):
            status_note = f"⚠️ TERSENTUH STOP LOSS (Low Rp {day_low:,.0f} ≤ SL Rp {float(sl):,.0f})"
        elif is_num(tp) and day_high >= float(tp):
            status_note = f"🎯 TERSENTUH TAKE PROFIT (High Rp {day_high:,.0f} ≥ TP Rp {float(tp):,.0f})"

        open_rows.append({
            "ticker": sym,
            "lots": lots,
            "avg_entry": avg_entry,
            "last_price": last_price,
            "stop_loss": sl,
            "target_price": tp,
            "unrealized_pnl": unreal_pnl,
            "unrealized_pct": unreal_pct,
            "unrealized_r": unr_r,
            "status_note": status_note,
            "opened_at": pos.get("opened_at", "-"),
        })

    total_equity = round(cash + total_market_val, 2)
    total_return_pct = round((total_equity - starting) / starting * 100.0, 2) if starting > 0 else 0.0

    # Closed trades stats
    n_closed = len(closed)
    wins = sum(1 for t in closed if float(t.get("net_pnl_idr", 0.0)) > 0)
    win_rate = round((wins / n_closed) * 100.0, 1) if n_closed > 0 else 0.0
    realized_pnl = round(sum(float(t.get("net_pnl_idr", 0.0)) for t in closed), 2)
    r_vals = [float(t["r_multiple"]) for t in closed if is_num(t.get("r_multiple"))]
    avg_r = round(sum(r_vals) / len(r_vals), 2) if r_vals else None

    return {
        "starting_capital_idr": starting,
        "cash_idr": cash,
        "market_value_idr": round(total_market_val, 2),
        "total_equity_idr": total_equity,
        "total_return_pct": total_return_pct,
        "open_positions": open_rows,
        "closed_count": n_closed,
        "wins": wins,
        "win_rate_pct": win_rate,
        "realized_pnl_idr": realized_pnl,
        "avg_r": avg_r,
        "recent_closed": closed[-5:][::-1],
    }


def format_status_telegram(summary: dict[str, Any], cache_fallback: bool = False) -> str:
    lines = [
        "💼 *PAPER TRADING LEDGER (SIMULASI BEI)*",
        "━━━━━━━━━━━━━━━━━━━━━",
        f"• *Total Ekuitas:* *Rp {summary['total_equity_idr']:,.0f}* ({summary['total_return_pct']:+.2f}% vs modal awal)",
        f"• *Kas Tersedia:* Rp {summary['cash_idr']:,.0f} | *Nilai Posisi:* Rp {summary['market_value_idr']:,.0f}",
        "",
        f"📂 *Posisi Terbuka ({len(summary['open_positions'])}):*",
    ]
    if not summary["open_positions"]:
        lines.append("• Belum ada posisi paper terbuka. Catat dengan `/paperbuy TICKER HARGA LOT [SL] [TP]`.")
    else:
        for p in summary["open_positions"]:
            r_str = f" | {p['unrealized_r']:+.2f}R" if is_num(p.get("unrealized_r")) else ""
            sl_str = f"SL Rp {float(p['stop_loss']):,.0f}" if is_num(p.get("stop_loss")) else "SL -"
            tp_str = f"TP Rp {float(p['target_price']):,.0f}" if is_num(p.get("target_price")) else "TP -"
            lines.append(
                f"• *{p['ticker']}* ({p['lots']} lot @ Rp {p['avg_entry']:,.0f}) → Kini *Rp {p['last_price']:,.0f}* "
                f"(*{p['unrealized_pct']:+.2f}%*{r_str} | Rp {p['unrealized_pnl']:+,.0f})"
            )
            lines.append(f"  _{sl_str} | {tp_str} | Masuk: {p['opened_at']}_")
            if p["status_note"]:
                lines.append(f"  {p['status_note']}")

    lines += ["", "📊 *Statistik Rekam Jejak (Closed Trades):*"]
    avg_r_str = f"{summary['avg_r']:+.2f}R" if is_num(summary.get("avg_r")) else "N/A"
    lines.append(
        f"• *Total Trade:* {summary['closed_count']} | *Win Rate:* {summary['win_rate_pct']:.1f}% "
        f"| *Avg R:* {avg_r_str} | *Realized PnL:* Rp {summary['realized_pnl_idr']:+,.0f}"
    )

    if summary["recent_closed"]:
        lines.append("• *Riwayat Terakhir:*")
        for t in summary["recent_closed"][:3]:
            rm = f" ({t['r_multiple']:+.2f}R)" if is_num(t.get("r_multiple")) else ""
            lines.append(
                f"  - {t['ticker']}: Rp {t['avg_entry']:,.0f} → Rp {t['exit_price']:,.0f} "
                f"({t['pnl_pct']:+.2f}%{rm})"
            )

    lines += [
        "",
        "💡 *Perintah:* `/paperbuy TICKER HARGA LOT [SL] [TP]` | `/papersell TICKER [HARGA] [LOT]`",
    ]
    if cache_fallback:
        lines.append(
            "⚠️ _Peringatan: PAPER_GIST_ID/token belum diset; ledger memakai Actions Cache yang dapat terhapus otomatis setelah ~7 hari._"
        )
    return "\n".join(lines).strip()


def _deliver_or_print(msg: str, dry_run: bool) -> int:
    if dry_run:
        print("\n" + "=" * 60 + "\n" + msg + "\n" + "=" * 60)
        return 0
    bot_token = os.getenv("BOT_TOKEN", "").strip()
    chat_id = os.getenv("CHAT_ID", "").strip()
    if not (bot_token and chat_id):
        log.error("BOT_TOKEN and CHAT_ID must be set (or use --dry-run).")
        return 1
    send_telegram(msg, bot_token, chat_id)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="IDX Paper Trading Ledger")
    parser.add_argument("command", nargs="?", default=os.getenv("PAPER_COMMAND", "status").lower(),
                        choices=["status", "buy", "sell", "reset"])
    parser.add_argument("ticker", nargs="?", default=os.getenv("PAPER_TICKER", ""))
    parser.add_argument("price", nargs="?", default=os.getenv("PAPER_PRICE", ""))
    parser.add_argument("lots", nargs="?", default=os.getenv("PAPER_LOTS", ""))
    parser.add_argument("--stop", default=os.getenv("PAPER_STOP", ""), help="Stop loss price")
    parser.add_argument("--target", default=os.getenv("PAPER_TARGET", ""), help="Take profit price")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    dry_run = args.dry_run or os.getenv("DRY_RUN", "").strip().lower() in {"1", "true", "yes"}

    try:
        if args.command == "reset":
            cap = parse_budget_str(args.ticker) or parse_budget_str(args.price)
            ledger = new_empty_ledger(cap)
            backend = save_ledger(ledger)
            msg = f"🔄 *Paper Ledger Direset*\nModal simulasi awal: *Rp {ledger['starting_capital_idr']:,.0f}*\nPenyimpanan: `{backend}`"
            return _deliver_or_print(msg, dry_run)

        ledger = load_ledger()

        if args.command == "buy":
            price_val = parse_budget_str(args.price) or 0.0
            lots_val = int(float(args.lots)) if args.lots else 0
            sl_val = parse_budget_str(args.stop) if args.stop else None
            tp_val = parse_budget_str(args.target) if args.target else None

            res = buy_paper(ledger, args.ticker, price_val, lots_val, stop_loss=sl_val, target_price=tp_val)
            backend = save_ledger(ledger)
            pos = res["position"]
            sl_str = f"Rp {float(pos['stop_loss']):,.0f}" if is_num(pos.get("stop_loss")) else "-"
            tp_str = f"Rp {float(pos['target_price']):,.0f}" if is_num(pos.get("target_price")) else "-"
            msg = (
                f"✅ *PAPER BUY DICATAT: {res['ticker']}*\n"
                f"• *Eksekusi:* {res['lots']} lot ({res['lots']*100:,} lbr) @ Rp {res['price']:,.0f}\n"
                f"• *Total Debit (incl. fee 0.15%):* Rp {res['total_cost']:,.0f}\n"
                f"• *Rencana Keluar:* SL {sl_str} | TP {tp_str}\n"
                f"• *Sisa Kas Paper:* Rp {res['cash_remaining']:,.0f}\n"
                f"_Disimpan ke {backend}_"
            )
            return _deliver_or_print(msg, dry_run)

        if args.command == "sell":
            sym = args.ticker.strip().upper().removesuffix(".JK")
            exit_p = parse_budget_str(args.price) if args.price else None
            if exit_p is None:
                q = fetch_latest_idx_quote(sym)
                if not q:
                    raise LedgerError(f"Harga pasar {sym} tidak tersedia. Cantumkan harga jual secara eksplisit.")
                exit_p = q["close"]
            lots_val = int(float(args.lots)) if args.lots else None

            res = sell_paper(ledger, sym, exit_p, lots=lots_val)
            backend = save_ledger(ledger)
            tr = res["trade"]
            r_str = f" | R-Multiple: *{tr['r_multiple']:+.2f}R*" if is_num(tr.get("r_multiple")) else ""
            msg = (
                f"🏁 *PAPER SELL DICATAT: {tr['ticker']}*\n"
                f"• *Jual:* {tr['lots']} lot @ Rp {tr['exit_price']:,.0f} (vs Avg Rp {tr['avg_entry']:,.0f})\n"
                f"• *Net PnL (incl. fee 0.25%):* *Rp {tr['net_pnl_idr']:+,.0f}* ({tr['pnl_pct']:+.2f}%){r_str}\n"
                f"• *Sisa Kas Paper:* Rp {res['cash_remaining']:,.0f}\n"
                f"_Disimpan ke {backend}_"
            )
            return _deliver_or_print(msg, dry_run)

        # status
        summary = evaluate_ledger_status(ledger)
        msg = format_status_telegram(summary, cache_fallback=is_using_actions_cache_fallback())
        return _deliver_or_print(msg, dry_run)

    except LedgerError as exc:
        err_msg = f"⚠️ *Paper Ledger Ditolak:* {exc}"
        if dry_run:
            print(err_msg)
            return 1
        bot_token = os.getenv("BOT_TOKEN", "").strip()
        chat_id = os.getenv("CHAT_ID", "").strip()
        if bot_token and chat_id:
            send_telegram(err_msg, bot_token, chat_id)
        log.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
