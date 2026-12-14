#!/usr/bin/env python3
"""
export_state.py - Schema-validated JSON exporters for the `data` branch & Streamlit dashboard.

Persists structured outputs from:
  - deep_agent.py  -> data/analyses/<TICKER>/<YYYY-MM-DD_HHMM>.json & latest.json
  - idx_scanner.py -> data/scanner/<YYYY-MM-DD_HHMM>.json & latest.json
  - morning_brief.py -> data/morning_brief/<YYYY-MM-DD_HHMM>.json & latest.json
  - consolidated index -> data/index.json

Security guardrail:
  This repository is public and the `data` branch may be fetched from public/raw GitHub URLs.
  Personal budget fields (`budget_input`, `budget_idr`, `lots`, `shares`, `max_risk_idr`, etc.)
  and personal ledger files (`paper_trades.json`) are strictly excluded and redacted.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

WIB = timezone(timedelta(hours=7), name="WIB")
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "data"
DEFAULT_WATCHLIST_PATH = BASE_DIR / "watchlist.json"
SCHEMA_VERSION = "1.0"

# Keys derived from personal portfolio capital that must never be exported publicly.
SENSITIVE_BUDGET_KEYS = frozenset({
    "budget_input",
    "budget_idr",
    "is_custom_budget",
    "max_risk_idr",
    "lots",
    "shares",
    "order_value_idr",
    "max_loss_idr",
    "max_gain_idr",
    "lots_by_risk",
    "lots_by_pos",
    "lots_by_cash",
})

REQUIRED_ANALYSIS_KEYS = (
    "schema_version",
    "kind",
    "exported_at",
    "ticker",
    "as_of",
    "company_name",
    "sector",
    "ohlcv_records",
    "technical",
    "fundamentals",
    "news",
    "volume_flow",
    "bull_thesis",
    "bear_thesis",
    "trader_plan",
    "risk_check",
    "time_machine",
    "history_backtest",
    "portfolio_decision",
)

_LOT_REGEX = re.compile(r"\b\d+\s*lot\b", re.IGNORECASE)
_RUPIAH_RISK_REGEX = re.compile(r"batas rugi Rp\s*[0-9.,]+", re.IGNORECASE)


def sanitize_json(value: Any) -> Any:
    """Recursively convert numpy/pandas/datetime objects and non-finite floats into valid JSON types."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)

    # Handle pandas Timestamp or numpy scalars without hard-importing numpy/pandas here
    type_mod = getattr(type(value), "__module__", "")
    if type_mod.startswith(("numpy", "pandas")) and hasattr(value, "item"):
        try:
            return sanitize_json(value.item())
        except Exception:  # noqa: BLE001
            pass
    if hasattr(value, "isoformat") and callable(value.isoformat):
        try:
            return value.isoformat()
        except Exception:  # noqa: BLE001
            pass
    if hasattr(value, "tolist") and callable(value.tolist):
        try:
            return sanitize_json(value.tolist())
        except Exception:  # noqa: BLE001
            pass

    if isinstance(value, dict):
        return {str(k): sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [sanitize_json(v) for v in value]

    # Fallback check for float-like objects
    try:
        f = float(value)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return str(value)


def _redact_risk_reasons(reasons: list[Any]) -> list[str]:
    cleaned: list[str] = []
    for item in reasons or []:
        text = str(item)
        text = _RUPIAH_RISK_REGEX.sub("batas risiko modal", text)
        cleaned.append(text)
    return cleaned


def redact_risk_check(risk_check: dict[str, Any] | None) -> dict[str, Any]:
    """Strip personal capital, lot counts, and IDR loss limits from risk_check."""
    if not isinstance(risk_check, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in risk_check.items():
        if k in SENSITIVE_BUDGET_KEYS:
            continue
        if k == "reasons" and isinstance(v, list):
            out[k] = _redact_risk_reasons(v)
        else:
            out[k] = v
    return sanitize_json(out)


def redact_portfolio_decision(
    decision: dict[str, Any] | None,
    max_risk_pct: float | None = None,
) -> dict[str, Any]:
    """Remove concrete lot counts derived from user capital while keeping qualitative/pct advice."""
    if not isinstance(decision, dict):
        return {}
    out = dict(decision)
    advice = str(out.get("allocation_advice") or "").strip()
    if _LOT_REGEX.search(advice):
        risk_str = f"{float(max_risk_pct):.1f}%" if isinstance(max_risk_pct, (int, float)) else "1.0%"
        out["allocation_advice"] = (
            f"Sesuaikan ukuran Lot dengan modal pada kalkulator dashboard (risiko maks. {risk_str}/posisi)"
        )
    for key in list(out.keys()):
        if key in SENSITIVE_BUDGET_KEYS:
            out.pop(key, None)
    return sanitize_json(out)


def _strip_sensitive_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            str(k): _strip_sensitive_keys(v)
            for k, v in obj.items()
            if str(k) not in SENSITIVE_BUDGET_KEYS
        }
    if isinstance(obj, list):
        return [_strip_sensitive_keys(v) for v in obj]
    return obj


def build_analysis_payload(
    state: dict[str, Any],
    exported_at: str | None = None,
) -> dict[str, Any]:
    """Construct a schema-v1.0 sanitized JSON payload from a finished Deep Agent state."""
    ts = exported_at or datetime.now(WIB).isoformat()
    raw_risk = state.get("risk_check") if isinstance(state.get("risk_check"), dict) else {}
    max_risk_pct = raw_risk.get("max_risk_pct") if isinstance(raw_risk, dict) else None

    raw_news = state.get("news") or []
    clean_news = []
    for n in raw_news:
        if isinstance(n, dict):
            clean_news.append({
                "title": n.get("title", ""),
                "source": n.get("source", ""),
                "link": n.get("link", ""),
                "published": n.get("published", ""),
                "tags": list(n.get("tags") or []),
            })

    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": "analysis",
        "exported_at": ts,
        "ticker": str(state.get("ticker") or "").strip().upper(),
        "as_of": str(state.get("as_of") or datetime.now(WIB).strftime("%Y-%m-%d")),
        "company_name": str(state.get("company_name") or state.get("ticker") or ""),
        "sector": str(state.get("sector") or "Unknown"),
        "quote_freshness": str(state.get("quote_freshness") or ""),
        "ohlcv_records": list(state.get("ohlcv_records") or []),
        "technical": _strip_sensitive_keys(dict(state.get("technical") or {})),
        "fundamentals": _strip_sensitive_keys(dict(state.get("fundamentals") or {})),
        "news": clean_news,
        "volume_flow": _strip_sensitive_keys(dict(state.get("volume_flow") or {})),
        "bull_thesis": str(state.get("bull_thesis") or ""),
        "bear_thesis": str(state.get("bear_thesis") or ""),
        "active_signal": _strip_sensitive_keys(dict(state["selected_signal"]))
        if isinstance(state.get("selected_signal"), dict)
        else None,
        "strategy_signals": _strip_sensitive_keys(list(state.get("strategy_signals") or [])),
        "strategy_backtest": _strip_sensitive_keys(dict(state["strategy_backtest"]))
        if isinstance(state.get("strategy_backtest"), dict)
        else None,
        "trader_plan": _strip_sensitive_keys(dict(state.get("trader_plan") or {})),
        "risk_check": redact_risk_check(raw_risk),
        "time_machine": _strip_sensitive_keys(dict(state.get("time_machine") or {})),
        "history_backtest": _strip_sensitive_keys(dict(state.get("history_backtest") or {})),
        "portfolio_decision": redact_portfolio_decision(
            state.get("portfolio_decision"),
            max_risk_pct=max_risk_pct if isinstance(max_risk_pct, (int, float)) else None,
        ),
    }
    return sanitize_json(payload)


def build_scanner_payload(
    scan_result: dict[str, Any],
    exported_at: str | None = None,
) -> dict[str, Any]:
    """Construct a schema-v1.0 JSON payload from idx_scanner output."""
    ts = exported_at or datetime.now(WIB).isoformat()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": "scanner",
        "exported_at": ts,
        "as_of": str(scan_result.get("as_of") or datetime.now(WIB).strftime("%Y-%m-%d")),
        "universe": str(scan_result.get("universe") or "IDX80"),
        "requested": scan_result.get("requested", 0),
        "usable": scan_result.get("usable", 0),
        "failed": scan_result.get("failed", 0),
        "illiquid": scan_result.get("illiquid", 0),
        "hit_count": scan_result.get("hit_count", 0),
        "hits": list(scan_result.get("hits") or []),
        "by_setup": dict(scan_result.get("by_setup") or {}),
        "quotes": dict(scan_result.get("quotes") or {}),
    }
    return sanitize_json(payload)


def build_morning_brief_payload(
    as_of: str,
    macro: dict[str, Any],
    sector_flows: dict[str, float],
    headlines: list[dict[str, Any]],
    brief_text: str,
    scan_as_of: str | None = None,
    exported_at: str | None = None,
) -> dict[str, Any]:
    """Construct a schema-v1.0 JSON payload from morning_brief run."""
    ts = exported_at or datetime.now(WIB).isoformat()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": "morning_brief",
        "exported_at": ts,
        "as_of": as_of,
        "macro": dict(macro or {}),
        "sector_flows": dict(sector_flows or {}),
        "headlines": list(headlines or []),
        "brief_text": brief_text,
        "scan_as_of": scan_as_of,
    }
    return sanitize_json(payload)


def _find_sensitive_keys(obj: Any, path: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub_path = f"{path}.{k}" if path else str(k)
            if str(k) in SENSITIVE_BUDGET_KEYS:
                found.append(sub_path)
            found.extend(_find_sensitive_keys(v, sub_path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found.extend(_find_sensitive_keys(item, f"{path}[{idx}]"))
    return found


def validate_payload(payload: dict[str, Any]) -> list[str]:
    """Validate exported JSON schema and privacy invariants. Returns list of error strings (empty = valid)."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["Payload must be a JSON object."]

    version = payload.get("schema_version")
    if version != SCHEMA_VERSION:
        errors.append(f"Unsupported schema_version: {version!r} (expected {SCHEMA_VERSION!r}).")

    kind = payload.get("kind")
    if kind not in {"analysis", "scanner", "morning_brief", "index"}:
        errors.append(f"Invalid kind: {kind!r}.")

    leaked = _find_sensitive_keys(payload)
    if leaked:
        errors.append(f"Sensitive personal-budget keys detected: {', '.join(leaked)}")

    if kind == "analysis":
        for key in REQUIRED_ANALYSIS_KEYS:
            if key not in payload:
                errors.append(f"Missing required analysis field: {key}")
        if not str(payload.get("ticker") or "").strip():
            errors.append("Analysis ticker must be non-empty.")
        for dict_key in ("technical", "fundamentals", "volume_flow", "trader_plan", "risk_check", "portfolio_decision"):
            if dict_key in payload and not isinstance(payload[dict_key], dict):
                errors.append(f"Field {dict_key} must be an object.")
        if "ohlcv_records" in payload and not isinstance(payload["ohlcv_records"], list):
            errors.append("Field ohlcv_records must be a list.")
        if "news" in payload and not isinstance(payload["news"], list):
            errors.append("Field news must be a list.")
        if payload.get("active_signal") is not None and not isinstance(payload["active_signal"], dict):
            errors.append("Field active_signal must be an object or null.")
        if payload.get("strategy_backtest") is not None and not isinstance(payload["strategy_backtest"], dict):
            errors.append("Field strategy_backtest must be an object or null.")
        if "strategy_signals" in payload and not isinstance(payload["strategy_signals"], list):
            errors.append("Field strategy_signals must be a list.")
    elif kind == "scanner":
        for key in ("as_of", "universe", "hits"):
            if key not in payload:
                errors.append(f"Missing required scanner field: {key}")
    elif kind == "morning_brief":
        for key in ("as_of", "macro", "sector_flows", "brief_text"):
            if key not in payload:
                errors.append(f"Missing required morning_brief field: {key}")
    elif kind == "index":
        if "tickers" not in payload or not isinstance(payload["tickers"], list):
            errors.append("Index payload requires list field 'tickers'.")

    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        errors.append(f"JSON serialization failed (e.g. NaN/Inf or unsupported type): {exc}")

    return errors


def write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    clean = sanitize_json(payload)
    errors = validate_payload(clean)
    if errors:
        raise ValueError(f"Invalid payload for {path.name}: {'; '.join(errors)}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    text = json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)
    return path


def _load_watchlist_safe(watchlist_path: Path) -> list[dict[str, Any]]:
    if not watchlist_path.exists():
        return []
    try:
        raw = json.loads(watchlist_path.read_text(encoding="utf-8"))
        items = raw.get("stocks") if isinstance(raw, dict) else raw
        if isinstance(items, list):
            out = []
            for item in items:
                if isinstance(item, dict) and item.get("ticker"):
                    out.append({
                        "ticker": str(item["ticker"]).strip().upper().removesuffix(".JK"),
                        "name": str(item.get("name") or ""),
                        "sector": str(item.get("sector") or ""),
                        "buy_below": item.get("buy_below"),
                        "sell_above": item.get("sell_above"),
                        "stop_loss": item.get("stop_loss"),
                    })
            return out
    except Exception:  # noqa: BLE001
        return []
    return []


def rebuild_index(
    data_dir: Path = DEFAULT_DATA_DIR,
    watchlist_path: Path = DEFAULT_WATCHLIST_PATH,
    exported_at: str | None = None,
) -> Path:
    """Scan data/analyses/*/latest.json and rebuild data/index.json."""
    analyses_dir = data_dir / "analyses"
    tickers_summary: list[dict[str, Any]] = []

    if analyses_dir.exists():
        for ticker_dir in sorted(analyses_dir.iterdir()):
            if not ticker_dir.is_dir():
                continue
            latest_file = ticker_dir / "latest.json"
            if not latest_file.exists():
                continue
            try:
                doc = json.loads(latest_file.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            tech = doc.get("technical") or {}
            dec = doc.get("portfolio_decision") or {}
            plan = doc.get("trader_plan") or {}
            risk = doc.get("risk_check") or {}
            tm = doc.get("time_machine") or {}
            ticker = str(doc.get("ticker") or ticker_dir.name).upper()
            tickers_summary.append({
                "ticker": ticker,
                "company_name": doc.get("company_name") or ticker,
                "sector": doc.get("sector") or "Unknown",
                "as_of": doc.get("as_of"),
                "exported_at": doc.get("exported_at"),
                "price": tech.get("price"),
                "change_1d": tech.get("change_1d"),
                "rating": dec.get("rating") or "N/A",
                "action": plan.get("action") or "",
                "entry_range": plan.get("entry_range") or "",
                "target_price": plan.get("target_price"),
                "stop_loss": plan.get("stop_loss"),
                "risk_verdict": risk.get("verdict") or "N/A",
                "p_target": tm.get("p_target"),
                "latest_path": f"analyses/{ticker}/latest.json",
            })

    scanner_latest = data_dir / "scanner" / "latest.json"
    scanner_as_of = None
    if scanner_latest.exists():
        try:
            scanner_as_of = json.loads(scanner_latest.read_text(encoding="utf-8")).get("as_of")
        except Exception:  # noqa: BLE001
            pass

    mb_latest = data_dir / "morning_brief" / "latest.json"
    mb_as_of = None
    if mb_latest.exists():
        try:
            mb_as_of = json.loads(mb_latest.read_text(encoding="utf-8")).get("as_of")
        except Exception:  # noqa: BLE001
            pass

    index_payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": "index",
        "exported_at": exported_at or datetime.now(WIB).isoformat(),
        "scanner_as_of": scanner_as_of,
        "morning_brief_as_of": mb_as_of,
        "watchlist": _load_watchlist_safe(watchlist_path),
        "tickers": tickers_summary,
    }
    return write_json_atomic(data_dir / "index.json", index_payload)


def export_analysis_state(
    state: dict[str, Any],
    data_dir: Path = DEFAULT_DATA_DIR,
    now_dt: datetime | None = None,
    watchlist_path: Path = DEFAULT_WATCHLIST_PATH,
) -> dict[str, Path]:
    """Write timestamped + latest analysis JSON and update data/index.json."""
    dt = now_dt or datetime.now(WIB)
    stamp = dt.strftime("%Y-%m-%d_%H%M")
    payload = build_analysis_payload(state, exported_at=dt.isoformat())
    ticker = payload["ticker"]
    if not ticker:
        raise ValueError("Cannot export analysis without a ticker.")

    ticker_dir = data_dir / "analyses" / ticker
    archive_path = write_json_atomic(ticker_dir / f"{stamp}.json", payload)
    latest_path = write_json_atomic(ticker_dir / "latest.json", payload)
    index_path = rebuild_index(data_dir=data_dir, watchlist_path=watchlist_path, exported_at=dt.isoformat())
    return {"archive": archive_path, "latest": latest_path, "index": index_path}


def export_scanner_state(
    scan_result: dict[str, Any],
    data_dir: Path = DEFAULT_DATA_DIR,
    now_dt: datetime | None = None,
    watchlist_path: Path = DEFAULT_WATCHLIST_PATH,
) -> dict[str, Path]:
    """Write timestamped + latest scanner JSON and update data/index.json."""
    dt = now_dt or datetime.now(WIB)
    stamp = dt.strftime("%Y-%m-%d_%H%M")
    payload = build_scanner_payload(scan_result, exported_at=dt.isoformat())
    scanner_dir = data_dir / "scanner"
    archive_path = write_json_atomic(scanner_dir / f"{stamp}.json", payload)
    latest_path = write_json_atomic(scanner_dir / "latest.json", payload)
    index_path = rebuild_index(data_dir=data_dir, watchlist_path=watchlist_path, exported_at=dt.isoformat())
    return {"archive": archive_path, "latest": latest_path, "index": index_path}


def export_morning_brief_state(
    as_of: str,
    macro: dict[str, Any],
    sector_flows: dict[str, float],
    headlines: list[dict[str, Any]],
    brief_text: str,
    scan_as_of: str | None = None,
    data_dir: Path = DEFAULT_DATA_DIR,
    now_dt: datetime | None = None,
    watchlist_path: Path = DEFAULT_WATCHLIST_PATH,
) -> dict[str, Path]:
    """Write timestamped + latest morning_brief JSON and update data/index.json."""
    dt = now_dt or datetime.now(WIB)
    stamp = dt.strftime("%Y-%m-%d_%H%M")
    payload = build_morning_brief_payload(
        as_of=as_of,
        macro=macro,
        sector_flows=sector_flows,
        headlines=headlines,
        brief_text=brief_text,
        scan_as_of=scan_as_of,
        exported_at=dt.isoformat(),
    )
    mb_dir = data_dir / "morning_brief"
    archive_path = write_json_atomic(mb_dir / f"{stamp}.json", payload)
    latest_path = write_json_atomic(mb_dir / "latest.json", payload)
    index_path = rebuild_index(data_dir=data_dir, watchlist_path=watchlist_path, exported_at=dt.isoformat())
    return {"archive": archive_path, "latest": latest_path, "index": index_path}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export state & rebuild data/index.json")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("rebuild-index", help="Rebuild data/index.json from existing latest.json files")
    args = parser.parse_args(argv)
    if args.cmd == "rebuild-index":
        idx_path = rebuild_index()
        print(f"Rebuilt {idx_path}")
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
