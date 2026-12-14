"""Offline logic tests (no network, no Telegram).

Run from the project root:
    .\\.venv\\Scripts\\python -m unittest discover -s tests -v
"""
from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
import export_state as es  # noqa: E402
import dashboard.logic as dl  # noqa: E402
import morning_brief as mb  # noqa: E402
import price_sentry as ps  # noqa: E402
import deep_agent as da  # noqa: E402
import idx_quant as iq  # noqa: E402
import idx_scanner as isc  # noqa: E402
import paper_ledger as pl  # noqa: E402
import pandas as pd  # noqa: E402
import backtest as bt  # noqa: E402
import strategies as st_mod  # noqa: E402
import strategies.base as sb  # noqa: E402
import strategies.levels as sl  # noqa: E402


class AlertRulesTest(unittest.TestCase):
    def test_buy_and_oversold_fire_sell_does_not(self) -> None:
        stock = {"ticker": "ANTM", "buy_below": 1300, "sell_above": 2000}
        snap = ps.Snapshot(price=1290.0, rsi=28.4, sma=1400.0, bar_date=date(2026, 10, 12))
        alerts = dict(ps.evaluate(stock, snap, 30))

        self.assertEqual(set(alerts), {"price_buy", "rsi_oversold"})
        self.assertTrue(alerts["price_buy"].startswith(
            "🚨 *BUY ALERT: ANTM*\nPrice dropped to *Rp 1,290*\n(Target: < Rp 1,300)"))
        self.assertTrue(alerts["rsi_oversold"].startswith(
            "📉 *TECHNICAL ALERT: ANTM OVERSOLD*\nRSI is currently at *28.4*."))

    def test_sell_with_missing_indicators(self) -> None:
        snap = ps.Snapshot(price=2150.0, rsi=None, sma=None, bar_date=date(2026, 10, 12))
        alerts = dict(ps.evaluate({"ticker": "MDKA", "sell_above": 2000}, snap, 30))

        self.assertEqual(list(alerts), ["price_sell"])
        self.assertIn("🎯 *SELL ALERT: MDKA*", alerts["price_sell"])

    def test_missing_or_invalid_thresholds_are_ignored(self) -> None:
        snap = ps.Snapshot(price=1290.0, rsi=50.0, sma=None, bar_date=date(2026, 10, 12))
        stock = {"ticker": "X", "buy_below": None, "sell_above": "bad"}
        self.assertEqual(ps.evaluate(stock, snap, 30), [])

    def test_stop_loss_fires_and_suppresses_buy_alert(self) -> None:
        stock = {"ticker": "ANTM", "buy_below": 2900, "sell_above": 3500, "stop_loss": 2750}
        snap = ps.Snapshot(price=2700.0, rsi=25.0, sma=3000.0, bar_date=date(2026, 10, 12))
        alerts = dict(ps.evaluate(stock, snap, 30))

        self.assertEqual(set(alerts), {"price_stop_loss", "rsi_oversold"})
        self.assertTrue(alerts["price_stop_loss"].startswith(
            "🛑 *STOP LOSS ALERT: ANTM*\nPrice dropped to *Rp 2,700*\n(Stop Loss: < Rp 2,750)"))

    def test_buy_fires_when_above_stop_loss_but_below_buy_below(self) -> None:
        stock = {"ticker": "ANTM", "buy_below": 2900, "sell_above": 3500, "stop_loss": 2750}
        snap = ps.Snapshot(price=2850.0, rsi=35.0, sma=3000.0, bar_date=date(2026, 10, 12))
        alerts = dict(ps.evaluate(stock, snap, 30))

        self.assertEqual(list(alerts), ["price_buy"])
        self.assertTrue(alerts["price_buy"].startswith(
            "🚨 *BUY ALERT: ANTM*\nPrice dropped to *Rp 2,850*\n(Target: < Rp 2,900)"))


class AlertLogTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "daily_alerts.log"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_stale_entries_cleared_and_today_kept(self) -> None:
        self.path.write_text(
            "2026-10-09|ANTM.JK_price_buy\n2026-10-12|BBRI.JK_rsi_oversold\n", encoding="utf-8")
        log = ps.AlertLog(self.path, "2026-10-12")

        self.assertTrue(log.has_fired("BBRI.JK_rsi_oversold"))
        self.assertFalse(log.has_fired("ANTM.JK_price_buy"))
        self.assertEqual(self.path.read_text(encoding="utf-8"), "2026-10-12|BBRI.JK_rsi_oversold\n")

    def test_recorded_alert_persists_until_next_day(self) -> None:
        ps.AlertLog(self.path, "2026-10-12").record("ANTM.JK_price_buy")

        self.assertTrue(ps.AlertLog(self.path, "2026-10-12").has_fired("ANTM.JK_price_buy"))
        self.assertEqual(ps.AlertLog(self.path, "2026-10-13").fired, set())
        self.assertEqual(self.path.read_text(encoding="utf-8"), "")


class MarketHoursTest(unittest.TestCase):
    CASES = [
        ((2026, 10, 12, 8, 59), False, "Mon pre-open"),
        ((2026, 10, 12, 9, 0), True, "Mon session I open"),
        ((2026, 10, 12, 12, 45), False, "Mon lunch break"),
        ((2026, 10, 12, 13, 30), True, "Mon session II"),
        ((2026, 10, 12, 15, 55), True, "Mon close + grace"),
        ((2026, 10, 12, 16, 15), False, "Mon after close"),
        ((2026, 10, 16, 11, 50), False, "Fri prayer break"),
        ((2026, 10, 16, 14, 0), True, "Fri session II"),
        ((2026, 10, 11, 10, 0), False, "Sunday"),
    ]

    def test_sessions(self) -> None:
        for parts, expected, label in self.CASES:
            with self.subTest(label):
                when = datetime(*parts, tzinfo=ps.WIB)
                self.assertIs(ps.market_status(when, grace_minutes=10)[0], expected)


class MorningBriefFormatTest(unittest.TestCase):
    HEADER = "🌅 *Morning Briefing - 12 Okt 2026*"

    def test_prompt_contains_formatted_data(self) -> None:
        now = datetime(2026, 10, 12, 8, 30, tzinfo=mb.WIB)
        macro = {
            "IHSG": {"close": 6093.76, "change_pct": 1.04, "as_of": "2026-10-09", "vol_ma": 2.1e8, "vol_ma_prev": 2.3e8, "vol_diff_pct": -7.5},
            "USD/IDR": {"close": 17875.0, "change_pct": 0.38, "as_of": "2026-10-09"},
            "Gold (Emas)": {"close": 2650.5, "change_pct": 0.8},
            "Crude Oil (WTI)": {"close": 71.5, "change_pct": -1.2},
        }
        flows = {"Perbankan": 12.5, "Energi & Batubara": -8.0}
        headlines = {
            "Kontan": [{"source": "Kontan", "title": "Rupiah melemah", "summary": "", "published": None}],
            "CNBC Indonesia": [],
        }
        prompt = mb.build_prompt(now, macro, flows, headlines)

        for needle in ("6,093.76", "Rp 17,875", "$2,650.50", "$71.50", "Morning Briefing - 12 Okt 2026",
                       "(feed tidak tersedia)", "WAKTU SAAT INI: Senin",
                       "*Makro & Pasar Global:*", "*Radar Berita & Katalis Utama Hari Ini:*",
                       "*Rotasi & Rekomendasi Sektor Unggulan:*", "/analyze <TICKER>"):
            self.assertIn(needle, prompt)

    def test_fallback_brief_structure(self) -> None:
        macro = {
            "IHSG": {"close": 6093.76, "change_pct": 1.04, "vol_diff_pct": -9.0},
            "USD/IDR": {"close": 17875.0, "change_pct": 0.38},
            "Gold (Emas)": {"close": 2650.0, "change_pct": 0.5},
            "Crude Oil (WTI)": {"close": 72.0, "change_pct": -0.8},
        }
        headlines = {"Kontan": [{"source": "Kontan", "title": "Rupiah Menguat", "summary": ""}]}
        flows = {"Perbankan": 12.5}
        fallback = mb.build_fallback_brief(self.HEADER, macro, headlines, flows=flows)

        self.assertIn("*Makro & Pasar Global:*", fallback)
        self.assertIn("*Radar Berita & Katalis Utama Hari Ini:*", fallback)
        self.assertIn("*Rotasi & Rekomendasi Sektor Unggulan:*", fallback)
        self.assertIn("/analyze <TICKER>", fallback)

    def test_model_output_sanitized_for_telegram(self) -> None:
        raw = "## Morning brief\n**Makro & Pasar:**\n• *IHSG:* 6.093 naik.\n\n\n* **BBRI:** laba solid\n```\nx\n```"
        out = mb.enforce_brief_format(raw, self.HEADER)

        self.assertTrue(out.startswith(self.HEADER))
        for forbidden in ("**", "```", "#", "\n\n\n"):
            self.assertNotIn(forbidden, out)
        self.assertIn("• *IHSG:*", out)
        self.assertIn("- *BBRI:*", out)

    def test_long_message_split_under_telegram_limit(self) -> None:
        chunks = mb.split_message("line\n" * 2000)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= mb.TELEGRAM_MAX_LEN for c in chunks))


class GeminiFallbackTest(unittest.TestCase):
    """Mocked client - verifies model order, fast-fail on 4xx, and fallback."""

    @staticmethod
    def _client_error(code: int) -> Exception:
        return mb.genai_errors.ClientError(code, {"error": {"code": code, "message": "x", "status": "X"}})

    def _run(self, side_effects: list) -> tuple[str | Exception, list[str]]:
        from unittest import mock

        calls: list[str] = []
        effects = iter(side_effects)

        def fake_generate(model: str, contents: str, config: object) -> object:
            calls.append(model)
            effect = next(effects)
            if isinstance(effect, Exception):
                raise effect
            return mock.Mock(text=effect)

        client = mock.Mock()
        client.models.generate_content.side_effect = fake_generate
        with mock.patch.object(mb.genai, "Client", return_value=client), \
                mock.patch.object(mb.time, "sleep"):
            try:
                result: str | Exception = mb.synthesize_brief("prompt", "key")
            except Exception as exc:  # noqa: BLE001
                result = exc
        return result, calls

    def test_defaults(self) -> None:
        self.assertEqual(mb.gemini_models(), ["gemini-4-hydrogen", "gemini-3.8-flash"])

    def test_primary_success(self) -> None:
        result, calls = self._run(["brief"])
        self.assertEqual((result, calls), ("brief", ["gemini-4-hydrogen"]))

    def test_404_skips_straight_to_fallback(self) -> None:
        result, calls = self._run([self._client_error(404), "pro brief"])
        self.assertEqual(result, "pro brief")
        self.assertEqual(calls, ["gemini-4-hydrogen", "gemini-3.8-flash"])

    def test_429_is_retried_on_same_model(self) -> None:
        result, calls = self._run([self._client_error(429), "brief"])
        self.assertEqual((result, calls), ("brief", ["gemini-4-hydrogen", "gemini-4-hydrogen"]))

    def test_all_models_failing_raises(self) -> None:
        result, calls = self._run([self._client_error(403), self._client_error(403)])
        self.assertIsInstance(result, RuntimeError)
        self.assertEqual(len(calls), 2)


class DeepAgentTest(unittest.TestCase):
    def test_normalize_ticker(self) -> None:
        self.assertEqual(da.normalize_ticker("bbri"), ("BBRI", "BBRI.JK"))
        self.assertEqual(da.normalize_ticker("ANTM.JK"), ("ANTM", "ANTM.JK"))
        self.assertEqual(da.normalize_ticker("  asii  "), ("ASII", "ASII.JK"))

    def test_pydantic_models(self) -> None:
        plan = da.TraderPlan(
            action="Akumulasi Beli",
            entry_range="Rp 3.000 - Rp 3.080",
            target_price=3500.0,
            stop_loss=2850.0,
            risk_reward_ratio=2.33,
            key_catalyst="Katalis dividen dan pertumbuhan kredit UMKM.",
            primary_risk="Risiko NPL jika daya beli melambat."
        )
        self.assertEqual(plan.action, "Akumulasi Beli")
        self.assertEqual(plan.target_price, 3500.0)
        self.assertEqual(plan.stop_loss, 2850.0)
        self.assertAlmostEqual(plan.risk_reward_ratio, 2.33)

        decision = da.PortfolioDecision(
            rating="OVERWEIGHT",
            time_horizon="2-6 minggu (Swing Trade)",
            allocation_advice="Alokasi 5-8% dari total portofolio saham",
            strategic_summary="Secara fundamental solid dengan valuasi atraktif."
        )
        self.assertEqual(decision.rating, "OVERWEIGHT")
        self.assertEqual(decision.time_horizon, "2-6 minggu (Swing Trade)")

    def test_graph_compilation(self) -> None:
        graph = da.build_deep_agent_graph()
        self.assertIsNotNone(graph)
        nodes = graph.nodes
        for expected in ("technical_analyst", "fundamentals_analyst", "news_analyst",
                         "volume_flow_analyst", "researcher_debate", "strategy_node", "trader_proposal",
                         "time_machine", "portfolio_manager", "report_assembler"):
            self.assertIn(expected, nodes)

    def test_split_ticker_and_budget(self) -> None:
        self.assertEqual(da.split_ticker_and_budget("BBRI 50jt"), ("BBRI", "50jt"))
        self.assertEqual(da.split_ticker_and_budget("ANTM", "100m"), ("ANTM", "100m"))

    def test_report_assembler_node(self) -> None:
        sample_state: da.AgentState = {
            "ticker": "BBRI",
            "symbol": "BBRI.JK",
            "company_name": "Bank Rakyat Indonesia",
            "sector": "Keuangan (Financials)",
            "quote_freshness": "Bar harian 2026-10-12 (delayed)",
            "technical": {
                "price": 3100.0,
                "change_1d": 1.5,
                "change_5d": 3.0,
                "sma_20": 3050.0,
                "sma_50": 3000.0,
                "sma_200": 3200.0,
                "ema_10": 3080.0,
                "rsi_14": 52.0,
                "atr_14": 80.0,
                "high_52w": 4000.0,
                "low_52w": 2800.0,
            },
            "fundamentals": {
                "pe": 8.5,
                "pbv": 1.8,
                "roe": 21.0,
                "der": 1.1,
                "div_yield": 5.5,
            },
            "volume_flow": {
                "vol_ratio_20d": 1.33,
                "flow_diagnosis": "🟢 Akumulasi Kuat",
            },
            "news": [
                {"title": "BBRI Catatkan Kinerja Positif Kuartal Ini", "tags": ["LABA"]}
            ],
            "bull_thesis": "Argumen bull yang solid.",
            "bear_thesis": "Argumen bear yang waspada.",
            "trader_plan": {
                "action": "Akumulasi Beli",
                "entry_range": "Rp 3,050 - Rp 3,100",
                "entry_mid": 3080.0,
                "target_price": 3300.0,
                "stop_loss": 2950.0,
                "risk_reward_ratio": 1.69,
                "key_catalyst": "Katalis laba solid",
                "primary_risk": "Risiko perlambatan kredit",
            },
            "risk_check": {
                "verdict": "PASS",
                "is_custom_budget": True,
                "live_rr": 1.54,
                "lots": 30,
                "shares": 3000,
                "order_value_idr": 9_300_000,
                "max_loss_idr": 480_000,
                "max_risk_pct": 1.0,
                "max_risk_idr": 500_000,
                "limiting_factor": "batas risiko maks",
                "reasons": [],
                "warnings": [],
            },
            "time_machine": {
                "available": True,
                "replays": 10000,
                "horizon_days": 15,
                "seed": 19,
                "p_target": 0.45,
                "p_stop": 0.30,
                "p_neither": 0.25,
                "p_green": 0.58,
                "avg_r": 0.35,
                "r_target": 1.69,
                "p5_close": 2920.0,
                "median_close": 3180.0,
                "p95_close": 3420.0,
                "verdict": "Cenderung ke Target",
                "notes": [],
            },
            "portfolio_decision": {
                "rating": "OVERWEIGHT",
                "time_horizon": "2-6 minggu",
                "allocation_advice": "5-8%",
                "strategic_summary": "Disarankan akumulasi bertahap.",
            },
        }

        result = da.report_assembler_node(sample_state)
        report = result["report_text"]
        self.assertIn("DEEP-DIVE STOCK INTELLIGENCE: BBRI", report)
        self.assertIn("Snapshot Harga:", report)
        self.assertIn("Katalis Berita Terkini:", report)
        self.assertIn("[LABA]", report)
        self.assertIn("Bull Researcher Thesis", report)
        self.assertIn("Bear Researcher Thesis", report)
        self.assertIn("Rencana Perdagangan (Trader Plan", report)
        self.assertIn("Risk Gatekeeper & Lot Sizing", report)
        self.assertIn("IDX Swing Time Machine", report)
        self.assertIn("Keputusan Akhir Portfolio Manager:", report)

    def test_split_message(self) -> None:
        long_text = "Baris uji coba telegram.\n" * 300
        chunks = da.split_message(long_text, limit=1000)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 1000 for c in chunks))


class IdxQuantTest(unittest.TestCase):
    def test_idx_tick_sizes_and_rounding(self) -> None:
        self.assertEqual(iq.idx_tick_size(150), 1)
        self.assertEqual(iq.idx_tick_size(350), 2)
        self.assertEqual(iq.idx_tick_size(1200), 5)
        self.assertEqual(iq.idx_tick_size(3100), 10)
        self.assertEqual(iq.idx_tick_size(7500), 25)

        # Conservative floor on stops
        self.assertEqual(iq.snap_to_idx_tick(2914, "floor"), 2910)
        self.assertEqual(iq.snap_to_idx_tick(353, "floor"), 352)
        self.assertEqual(iq.snap_to_idx_tick(7520, "floor"), 7500)

    def test_parse_budget_str(self) -> None:
        self.assertEqual(iq.parse_budget_str("50jt"), 50_000_000.0)
        self.assertEqual(iq.parse_budget_str("100m"), 100_000_000.0)
        self.assertEqual(iq.parse_budget_str("1,5miliar"), 1_500_000_000.0)
        self.assertEqual(iq.parse_budget_str("Rp 25.000.000"), 25_000_000.0)
        self.assertEqual(iq.parse_budget_str("2.910"), 2910.0)
        self.assertEqual(iq.parse_budget_str("3250.0"), 3250.0)
        self.assertIsNone(iq.parse_budget_str(""))
        self.assertIsNone(iq.parse_budget_str("-500"))

    def test_validate_and_normalize_plan_fixes_broken_levels(self) -> None:
        # Stop > entry and target < entry -> fixed to valid ticks & strict stop < entry < target
        norm = iq.validate_and_normalize_plan(
            entry_low=2913, entry_high=2918,
            target_price=2800, stop_loss=3000,
            current_price=2920, atr=80,
        )
        self.assertLess(norm["stop_loss"], norm["entry_low"])
        self.assertGreater(norm["target_price"], norm["entry_high"])
        self.assertEqual(norm["stop_loss"] % 10, 0)
        self.assertEqual(norm["target_price"] % 10, 0)
        expected_rr = round((norm["target_price"] - norm["entry_mid"]) / (norm["entry_mid"] - norm["stop_loss"]), 2)
        self.assertAlmostEqual(norm["risk_reward_ratio"], expected_rr)

    def test_size_idx_position_pass_and_block(self) -> None:
        cfg = iq.RiskConfig(budget_idr=100_000_000.0, max_risk_pct=1.0, max_position_pct=25.0, min_reward_risk=1.5)
        ok = iq.size_idx_position(entry_price=3000, stop_loss=2850, target_price=3400, current_price=3000, config=cfg)
        self.assertEqual(ok["verdict"], "PASS")
        self.assertGreater(ok["lots"], 0)
        self.assertLessEqual(ok["max_loss_idr"], 1_000_000.0)
        self.assertEqual(ok["order_value_idr"], ok["lots"] * 100 * 3000)

        # Ran past target -> BLOCK
        past = iq.size_idx_position(entry_price=3000, stop_loss=2850, target_price=3400, current_price=3450, config=cfg)
        self.assertEqual(past["verdict"], "BLOCK")

        # Low R:R -> BLOCK
        bad_rr = iq.size_idx_position(entry_price=3000, stop_loss=2800, target_price=3150, current_price=3000, config=cfg)
        self.assertEqual(bad_rr["verdict"], "BLOCK")
        self.assertTrue(any("Risk/Reward" in r for r in bad_rr["reasons"]))

    def test_time_machine_seed_reproducibility_and_stop_first(self) -> None:
        # 60 clean alternating bars around 1000
        rows = []
        price = 1000.0
        for i in range(65):
            prev = price
            price = prev * (1.012 if i % 2 == 0 else 0.992)
            rows.append({
                "Open": prev,
                "High": max(prev, price) * 1.005,
                "Low": min(prev, price) * 0.995,
                "Close": price,
                "Volume": 1_000_000,
            })
        df = pd.DataFrame(rows)
        r1 = iq.run_swing_time_machine(df, entry=1000, stop=940, target=1120, horizon_days=15, replays=500, seed=19)
        r2 = iq.run_swing_time_machine(df, entry=1000, stop=940, target=1120, horizon_days=15, replays=500, seed=19)
        self.assertTrue(r1["available"])
        self.assertEqual(r1, r2)
        self.assertAlmostEqual(r1["p_target"] + r1["p_stop"] + r1["p_neither"], 1.0, places=3)

        # Extreme wide high/low hitting BOTH target and stop in single bar -> conservative stop-first rule guarantees stop wins
        wide_rows = [{"Open": 1000.0, "High": 1250.0, "Low": 800.0, "Close": 1000.0, "Volume": 1_000_000} for _ in range(55)]
        df_wide = pd.DataFrame(wide_rows)
        r_wide = iq.run_swing_time_machine(df_wide, entry=1000, stop=900, target=1100, horizon_days=5, replays=200, seed=19)
        self.assertTrue(r_wide["available"])
        self.assertEqual(r_wide["p_stop"], 1.0)
        self.assertEqual(r_wide["p_target"], 0.0)

    def test_replay_historical_setup_and_news_tags(self) -> None:
        # Flat consolidation at 1000 then sharp breakout that hits target
        closes = [1000.0] * 35 + [1080.0, 1110.0, 1150.0, 1190.0] + [1200.0] * 25
        df = pd.DataFrame({
            "Open": closes,
            "High": [c * 1.01 for c in closes],
            "Low": [c * 0.99 for c in closes],
            "Close": closes,
            "Volume": [1_000_000] * len(closes),
        })
        hist = iq.replay_historical_setup(df, target_r=1.5, horizon_days=10)
        self.assertTrue(hist["available"])
        self.assertGreaterEqual(hist["setups"]["breakout_20d"]["triggered"], 1)

        self.assertIn("DIVIDEN", iq.tag_news_headline("BBRI Siap Bagi Dividen Interim Tahun Buku"))
        self.assertIn("UMA/SUSPENSI", iq.tag_news_headline("BEI Pantau Ketat Saham X Masuk Radar UMA dan Suspensi"))


class IdxScannerTest(unittest.TestCase):
    def test_scan_frames_detects_setups_and_sorts_by_turnover(self) -> None:
        dates = pd.date_range("2026-08-01", periods=35, freq="B")

        # 1. Breakout 20D (High turnover)
        c_brk = [2000.0] * 34 + [2150.0]
        df_brk = pd.DataFrame({"Close": c_brk, "Volume": [20_000_000] * 35}, index=dates)

        # 2. Bull Flag: 10D run > 10% before last 5, then last 5 inside tight range (<5%)
        c_flag = [1000.0] * 19 + [1000 + i * 20 for i in range(11)] + [1205.0, 1210.0, 1200.0, 1212.0, 1208.0]
        df_flag = pd.DataFrame({"Close": c_flag, "Volume": [10_000_000] * 35}, index=dates)

        # 3. Reclaim MA20: dips under MA20 at -2 then closes above MA20 at -1
        c_ma = [1000.0] * 33 + [960.0, 1020.0]
        df_ma = pd.DataFrame({"Close": c_ma, "Volume": [8_000_000] * 35}, index=dates)

        # 4. Illiquid gocap stock: should be filtered out despite breakout
        c_gocap = [50.0] * 34 + [60.0]
        df_gocap = pd.DataFrame({"Close": c_gocap, "Volume": [10_000] * 35}, index=dates)

        out = isc.scan_frames({
            "BBRI": df_brk,
            "ANTM": df_flag,
            "TLKM": df_ma,
            "GOCAP": df_gocap,
        }, min_price=100.0, min_turnover_idr=5_000_000_000.0)

        self.assertEqual(out["requested"], 4)
        self.assertEqual(out["usable"], 4)
        self.assertEqual(out["illiquid"], 1)
        hit_tickers = [h["ticker"] for h in out["hits"]]
        self.assertIn("BBRI", hit_tickers)
        self.assertIn("ANTM", hit_tickers)
        self.assertIn("TLKM", hit_tickers)
        self.assertNotIn("GOCAP", hit_tickers)
        # BBRI has highest turnover (2150 * 20M = 43B), so must come first
        self.assertEqual(out["hits"][0]["ticker"], "BBRI")
        self.assertIn("breakout_20d", out["hits"][0]["setups"])

    def test_scan_frames_attaches_strategy_levels_and_formats_telegram(self) -> None:
        df_brk = StrategiesTest._build_breakout_series(last_close=2030.0, last_vol=2_200_000.0).copy()
        df_brk["Volume"] = 10_000_000.0
        df_brk.loc[df_brk.index[-1], "Volume"] = 22_000_000.0

        df_pb = StrategiesTest._build_pullback_series(vol_last=5_500_000.0).copy()
        df_pb.loc[df_pb.index[:-4], "Volume"] = 10_000_000.0

        out = isc.scan_frames(
            {"BBCA": df_brk, "BBRI": df_pb},
            sector_map={"BBCA": "Perbankan", "BBRI": "Perbankan"},
            min_price=100.0,
            min_turnover_idr=5_000_000_000.0,
        )
        by_ticker = {h["ticker"]: h for h in out["hits"]}
        self.assertIn("BBCA", by_ticker)
        self.assertIn("BBRI", by_ticker)
        self.assertIn("breakout_20d", by_ticker["BBCA"]["setups"])
        self.assertIn("pullback_uptrend", by_ticker["BBRI"]["setups"])
        self.assertGreater(by_ticker["BBCA"]["target_price"], by_ticker["BBCA"]["entry_high"])
        self.assertLess(by_ticker["BBRI"]["stop_loss"], by_ticker["BBRI"]["entry_low"])

        tg_msg = isc.format_scanner_telegram(out)
        self.assertIn("Entry", tg_msg)
        self.assertIn("SL Rp", tg_msg)
        self.assertIn("TP Rp", tg_msg)

        rows = dl.normalize_scanner_rows(out)
        row_bbri = [r for r in rows if r["Ticker"] == "BBRI"][0]
        self.assertNotEqual(row_bbri["Entry Zone"], "-")
        self.assertIsNotNone(row_bbri["Stop Loss"])
        self.assertIsNotNone(row_bbri["Target (TP)"])


class PaperLedgerTest(unittest.TestCase):
    def test_buy_status_sell_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paper_trades.json"
            ledger = pl.new_empty_ledger(50_000_000.0)

            res_buy = pl.buy_paper(ledger, "bbri", 2900, 10, stop_loss=2750, target_price=3300)
            self.assertEqual(res_buy["ticker"], "BBRI")
            self.assertEqual(res_buy["lots"], 10)
            self.assertGreater(res_buy["fee"], 0)
            pl.save_ledger(ledger, local_path=path, gist_id="", gist_token="")

            reloaded = pl.load_ledger(local_path=path, gist_id="", gist_token="")
            # Mark-to-market detects intraday breach of Stop Loss
            summary = pl.evaluate_ledger_status(
                reloaded,
                quote_fn=lambda sym: {"close": 2800.0, "high": 2850.0, "low": 2740.0, "date": "2026-11-18"},
            )
            self.assertEqual(len(summary["open_positions"]), 1)
            self.assertIn("TERSENTUH STOP LOSS", summary["open_positions"][0]["status_note"])

            # Insufficient cash raises LedgerError
            with self.assertRaises(pl.LedgerError):
                pl.buy_paper(reloaded, "BBCA", 9000, 100)

            # Profitable sell updates closed trades and R-multiple
            res_sell = pl.sell_paper(reloaded, "BBRI", 3200)
            self.assertGreater(res_sell["trade"]["net_pnl_idr"], 0)
            self.assertEqual(res_sell["trade"]["r_multiple"], 2.0)

            summary_after = pl.evaluate_ledger_status(reloaded, quote_fn=lambda sym: None)
            self.assertEqual(summary_after["closed_count"], 1)
            self.assertEqual(summary_after["win_rate_pct"], 100.0)
            self.assertEqual(summary_after["avg_r"], 2.0)

    def test_actions_cache_fallback_warning(self) -> None:
        self.assertTrue(pl.is_using_actions_cache_fallback(gist_id="", gist_token="", actions_cache_env="1"))
        self.assertFalse(pl.is_using_actions_cache_fallback(gist_id="abc", gist_token="tok", actions_cache_env="1"))
        self.assertFalse(pl.is_using_actions_cache_fallback(gist_id="", gist_token="", actions_cache_env="0"))

        summary = pl.evaluate_ledger_status(pl.new_empty_ledger(50_000_000.0), quote_fn=lambda sym: None)
        msg_no_warn = pl.format_status_telegram(summary, cache_fallback=False)
        msg_warn = pl.format_status_telegram(summary, cache_fallback=True)
        self.assertNotIn("7 hari", msg_no_warn)
        self.assertIn("7 hari", msg_warn)
        self.assertIn("Actions Cache", msg_warn)


class CloudflareWorkerSecurityTest(unittest.TestCase):
    def test_worker_is_fail_closed_for_missing_secrets(self) -> None:
        worker_src = (Path(__file__).resolve().parent.parent / "scripts" / "cloudflare_worker.js").read_text(encoding="utf-8")
        self.assertIn("if (!expectedSecret || !allowedChatId)", worker_src)
        self.assertIn("Actions: Read and write", worker_src)
        self.assertNotIn("ALLOWED_CHAT_ID: (Optional)", worker_src)
        self.assertNotIn("SECRET_TOKEN: (Optional)", worker_src)


class PriceSentryUpgradeTest(unittest.TestCase):
    def test_pct_move_and_volume_badge(self) -> None:
        snap = ps.Snapshot(
            price=3150.0,
            rsi=62.0,
            sma=3000.0,
            bar_date=date(2026, 11, 18),
            prev_close=3000.0,
            change_pct=5.0,
            vol_ratio=2.1,
        )
        alerts = dict(ps.evaluate({"ticker": "BBRI", "buy_below": 2850, "sell_above": 3450}, snap, 30.0))
        self.assertIn("pct_move", alerts)
        self.assertIn("VOLATILITY SURGE: BBRI (+5.00%)", alerts["pct_move"])
        self.assertIn("Vol: 2.1x 20D", alerts["pct_move"])


class ExportStateTest(unittest.TestCase):
    def test_export_analysis_sanitizes_nan_and_redacts_budget_and_builds_index(self) -> None:
        sample_state = {
            "ticker": "BBRI",
            "as_of": "2026-11-18",
            "company_name": "PT Bank Rakyat Indonesia",
            "sector": "Perbankan",
            "budget_input": "50jt",
            "ohlcv_records": [
                {"Date": "2026-11-18", "Open": np.float64(2900.0), "High": 2950.0, "Low": 2880.0, "Close": 2910.0, "Volume": np.int64(120_000_000)}
            ],
            "technical": {"price": np.float64(2910.0), "rsi_14": float("nan"), "sma_20": float("inf")},
            "fundamentals": {"pe": 8.2, "pbv": 1.65},
            "news": [{"title": "Laba BBRI Naik", "source": "Kontan", "link": "https://example.com", "published": "2026-11-18", "tags": ["LABA"]}],
            "volume_flow": {"vol_ratio_20d": 1.4, "signal": "Akumulasi"},
            "bull_thesis": "Valuasi murah",
            "bear_thesis": "Kredit mikro melambat",
            "trader_plan": {"action": "Akumulasi Beli", "entry_range": "Rp 2.880 - Rp 2.920", "entry_mid": 2900.0, "target_price": 3300.0, "stop_loss": 2750.0, "risk_reward_ratio": 2.67},
            "risk_check": {
                "verdict": "BLOCK",
                "reasons": ["1 Lot minimal membutuhkan risiko ~Rp 200,000, melebihi batas rugi Rp 500,000 (1.0% modal)."],
                "warnings": [],
                "budget_idr": 50_000_000.0,
                "is_custom_budget": True,
                "max_risk_pct": 1.0,
                "max_risk_idr": 500_000.0,
                "lots": 11,
                "shares": 1100,
                "order_value_idr": 3_190_000.0,
                "live_rr": 2.67,
            },
            "time_machine": {"available": True, "p_target": 0.42, "p_stop": 0.25, "p_neither": 0.33, "avg_r": 0.45},
            "history_backtest": {"available": True, "setups": {}},
            "portfolio_decision": {
                "rating": "OVERWEIGHT",
                "time_horizon": "2-6 minggu",
                "allocation_advice": "11 Lot (maks. 1.0% risiko modal)",
                "strategic_summary": "Layak pantau.",
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            wl = Path(tmp) / "watchlist.json"
            wl.write_text('[{"ticker": "BBRI", "sector": "Perbankan", "buy_below": 2850, "sell_above": 3450, "stop_loss": 2700}]', encoding="utf-8")

            dt = datetime(2026, 11, 18, 9, 30, tzinfo=es.WIB)
            paths = es.export_analysis_state(sample_state, data_dir=data_dir, now_dt=dt, watchlist_path=wl)

            self.assertTrue((data_dir / "analyses" / "BBRI" / "2026-11-18_0930.json").exists())
            self.assertTrue(paths["latest"].exists())
            self.assertTrue(paths["index"].exists())

            saved = json.loads(paths["latest"].read_text(encoding="utf-8"))
            self.assertEqual(saved["schema_version"], es.SCHEMA_VERSION)
            self.assertIsNone(saved["technical"]["rsi_14"])
            self.assertIsNone(saved["technical"]["sma_20"])
            self.assertEqual(saved["ohlcv_records"][0]["Volume"], 120_000_000)
            self.assertNotIn("budget_input", saved)
            self.assertNotIn("lots", saved["risk_check"])
            self.assertNotIn("budget_idr", saved["risk_check"])
            self.assertNotIn("500,000", saved["risk_check"]["reasons"][0])
            self.assertNotIn("11 Lot", saved["portfolio_decision"]["allocation_advice"])
            self.assertEqual(es.validate_payload(saved), [])

            idx = json.loads(paths["index"].read_text(encoding="utf-8"))
            self.assertEqual(len(idx["tickers"]), 1)
            self.assertEqual(idx["tickers"][0]["rating"], "OVERWEIGHT")
            self.assertEqual(idx["watchlist"][0]["ticker"], "BBRI")

            bad = dict(saved)
            bad["schema_version"] = "0.0"
            bad["risk_check"] = {"verdict": "PASS", "lots": 5}
            errs = es.validate_payload(bad)
            self.assertGreaterEqual(len(errs), 2)

    def test_export_scanner_and_morning_brief(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            wl = Path(tmp) / "watchlist.json"
            wl.write_text("[]", encoding="utf-8")
            dt = datetime(2026, 11, 18, 8, 25, tzinfo=es.WIB)

            scan_res = {
                "as_of": "2026-11-18",
                "universe": "IDX80",
                "requested": 1,
                "usable": 1,
                "failed": 0,
                "illiquid": 0,
                "hit_count": 1,
                "hits": [{"ticker": "BBRI", "setups": ["breakout_20d"], "close": 3100.0}],
                "by_setup": {"breakout_20d": [{"ticker": "BBRI"}]},
                "quotes": {"BBRI": {"close": 3100.0, "bar_date": "2026-11-18"}},
            }
            es.export_scanner_state(scan_res, data_dir=data_dir, now_dt=dt, watchlist_path=wl)
            es.export_morning_brief_state(
                as_of="2026-11-18",
                macro={"IHSG": {"close": 7200.0, "change_pct": 0.5}},
                sector_flows={"Perbankan": 12.3},
                headlines=[],
                brief_text="Ringkasan pagi",
                scan_as_of="2026-11-18",
                data_dir=data_dir,
                now_dt=dt,
                watchlist_path=wl,
            )
            idx = json.loads((data_dir / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(idx["scanner_as_of"], "2026-11-18")
            self.assertEqual(idx["morning_brief_as_of"], "2026-11-18")

    def test_load_repo_watchlist_object_format(self) -> None:
        loaded = es._load_watchlist_safe(es.DEFAULT_WATCHLIST_PATH)
        tickers = {row["ticker"] for row in loaded}
        self.assertGreaterEqual(len(loaded), 6)
        self.assertTrue({"BBRI", "ANTM", "TLKM"}.issubset(tickers))


class DashboardLogicTest(unittest.TestCase):
    def test_password_gate_and_url_builder(self) -> None:
        self.assertFalse(dl.verify_password("secret", ""))
        self.assertFalse(dl.verify_password("secret", "   "))
        self.assertFalse(dl.verify_password("wrong", "secret"))
        self.assertTrue(dl.verify_password("secret", "secret"))

        self.assertEqual(
            dl.build_raw_data_url("https://raw.githubusercontent.com/u/r/data/data/", "/analyses/BBRI/latest.json"),
            "https://raw.githubusercontent.com/u/r/data/data/analyses/BBRI/latest.json",
        )
        with self.assertRaises(ValueError):
            dl.build_raw_data_url("https://example.com/data", "../secret.json")

    def test_watchlist_distances_and_indicators_and_lot_calc(self) -> None:
        wl = [
            {"ticker": "BBRI", "sector": "Perbankan", "buy_below": 3000, "sell_above": 3500, "stop_loss": 2800},
            {"ticker": "ANTM", "sector": "Tambang", "buy_below": 0, "sell_above": 2000, "stop_loss": 1400},
            {"ticker": "TLKM", "sector": "Telko", "buy_below": 2500, "sell_above": 3000, "stop_loss": 2300},
        ]
        quotes = {
            "BBRI": {"close": 2950.0, "bar_date": "2026-11-18"},
            "ANTM": {"close": 1350.0, "bar_date": "2026-11-18"},
        }
        rows = dl.compute_watchlist_distances(wl, quotes=quotes, index_tickers=[{"ticker": "TLKM", "price": 3100.0}])
        by_t = {r["Ticker"]: r for r in rows}
        self.assertEqual(by_t["BBRI"]["Zone"], "IN BUY ZONE")
        self.assertIsNone(by_t["ANTM"]["Buy Below"])
        self.assertEqual(by_t["ANTM"]["Zone"], "STOP BREACHED")
        self.assertEqual(by_t["TLKM"]["Zone"], "ABOVE TARGET")

        dates = pd.date_range("2026-01-01", periods=60, freq="B")
        ohlcv = [
            {
                "Date": d.strftime("%Y-%m-%d"),
                "Open": 1000.0 + i,
                "High": 1010.0 + i,
                "Low": 990.0 + i,
                "Close": 1005.0 + i,
                "Volume": 1_000_000,
            }
            for i, d in enumerate(dates)
        ]
        df_ind = dl.prepare_ohlcv_indicators(ohlcv)
        self.assertEqual(len(df_ind), 60)
        self.assertTrue(df_ind["SMA20"].notna().iloc[-1])
        self.assertTrue(df_ind["SMA50"].notna().iloc[-1])
        self.assertTrue(df_ind["EMA10"].notna().iloc[-1])
        self.assertTrue(df_ind["RSI14"].notna().iloc[-1])
        self.assertTrue(df_ind["MACD_line"].notna().iloc[-1])

        calc = dl.compute_lot_calculator(
            budget_idr=50_000_000.0,
            max_risk_pct=1.0,
            entry_price=3000.0,
            stop_loss=2800.0,
            target_price=3400.0,
            current_price=3000.0,
        )
        self.assertEqual(calc["verdict"], "PASS")
        self.assertGreaterEqual(calc["lots"], 1)

    def test_private_paper_visibility_and_metrics_and_app_syntax(self) -> None:
        self.assertFalse(dl.has_private_paper_source({"dashboard_password": "x"}))
        self.assertFalse(dl.has_private_paper_source({"paper_gist_id": "abc"}))
        self.assertTrue(dl.has_private_paper_source({"paper_gist_id": "abc", "paper_gist_token": "tok"}))
        self.assertTrue(dl.has_private_paper_source({"paper_ledger_path": "paper_trades.json"}))

        ledger = pl.new_empty_ledger(50_000_000.0)
        pl.buy_paper(ledger, "BBRI", 2900, 10, stop_loss=2750, target_price=3300)
        pl.sell_paper(ledger, "BBRI", 3200)
        metrics = dl.compute_paper_metrics(ledger, quotes={})
        self.assertEqual(metrics["closed_count"], 1)
        self.assertEqual(metrics["r_multiples"], [2.0])
        self.assertEqual(len(metrics["equity_curve"]), 2)

        app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
        app_src = app_path.read_text(encoding="utf-8")
        ast.parse(app_src)
        self.assertIn('"scrollZoom": True', app_src)
        self.assertIn('dragmode="pan"', app_src)

    def test_compute_initial_viewport_scaling_and_timeframe(self) -> None:
        dates = pd.date_range("2025-01-01", periods=300, freq="B")
        ohlcv = [
            {
                "Date": d.strftime("%Y-%m-%d"),
                "Open": 1000.0 + i,
                "High": 1020.0 + i,
                "Low": 980.0 + i,
                "Close": 1010.0 + i,
                "Volume": 1_000_000,
            }
            for i, d in enumerate(dates)
        ]
        df_ind = dl.prepare_ohlcv_indicators(ohlcv)
        x_1m, y_tight = dl.compute_initial_viewport(df_ind, timeframe="1M", vertical_pad_pct=5.0)
        x_all, y_wide = dl.compute_initial_viewport(df_ind, timeframe="All", vertical_pad_pct=35.0)
        _, y_compressed = dl.compute_initial_viewport(df_ind, timeframe="1M", vertical_pad_pct=35.0)

        self.assertIsNotNone(x_1m)
        self.assertIsNotNone(x_all)
        self.assertGreater(x_1m[0], x_all[0])
        self.assertEqual(x_1m[1], x_all[1])
        self.assertIsNotNone(y_tight)
        self.assertIsNotNone(y_wide)
        self.assertIsNotNone(y_compressed)
        # Higher vertical padding widens the y-range so candles render shorter/more compact
        self.assertGreater(y_compressed[1] - y_compressed[0], y_tight[1] - y_tight[0])

        x_cat, _ = dl.compute_initial_viewport(df_ind, timeframe="5m", vertical_pad_pct=8.0, use_category_index=True)
        self.assertEqual(x_cat, [300 - 90 - 0.5, 299 + 2.5])

    def test_intraday_yahoo_parser_4h_resampling_and_tradingview_widget(self) -> None:
        self.assertEqual(dl.yahoo_chart_params_for_interval("5m"), ("5m", "5d", 90))
        self.assertEqual(dl.yahoo_chart_params_for_interval("1H"), ("60m", "1mo", 90))
        self.assertEqual(dl.yahoo_chart_params_for_interval("4H"), ("60m", "3mo", 90))
        self.assertEqual(dl.yahoo_chart_params_for_interval("1D"), ("1d", "2y", 130))

        # 2026-11-18 02:00 UTC = 09:00 WIB, 03:00 UTC = 10:00 WIB (Session 1)
        # 2026-11-18 06:30 UTC = 13:30 WIB, 07:30 UTC = 14:30 WIB (Session 2)
        from datetime import timezone as _tz
        ts = [
            int(datetime(2026, 11, 18, 2, 0, tzinfo=_tz.utc).timestamp()),
            int(datetime(2026, 11, 18, 3, 0, tzinfo=_tz.utc).timestamp()),
            int(datetime(2026, 11, 18, 6, 30, tzinfo=_tz.utc).timestamp()),
            int(datetime(2026, 11, 18, 7, 30, tzinfo=_tz.utc).timestamp()),
        ]
        payload = {
            "chart": {
                "result": [
                    {
                        "timestamp": ts,
                        "indicators": {
                            "quote": [
                                {
                                    "open": [3000, 3020, 3050, 3080],
                                    "high": [3030, 3060, 3090, 3120],
                                    "low": [2990, 3010, 3040, 3070],
                                    "close": [3020, 3050, 3080, 3110],
                                    "volume": [100_000, 150_000, 200_000, 250_000],
                                }
                            ]
                        },
                    }
                ]
            }
        }
        bars_1h = dl.parse_yahoo_chart_payload(payload, interval="1H")
        self.assertEqual(len(bars_1h), 4)
        self.assertEqual(bars_1h[0]["Date"], "2026-11-18 09:00")

        bars_4h = dl.parse_yahoo_chart_payload(payload, interval="4H")
        self.assertEqual(len(bars_4h), 2)
        self.assertEqual(bars_4h[0]["Date"], "2026-11-18 09:00")
        self.assertEqual(bars_4h[0]["Open"], 3000.0)
        self.assertEqual(bars_4h[0]["High"], 3060.0)
        self.assertEqual(bars_4h[0]["Low"], 2990.0)
        self.assertEqual(bars_4h[0]["Close"], 3050.0)
        self.assertEqual(bars_4h[0]["Volume"], 250_000.0)
        self.assertEqual(bars_4h[1]["Date"], "2026-11-18 13:00")
        self.assertEqual(bars_4h[1]["Close"], 3110.0)

        df_intra = dl.prepare_ohlcv_indicators(bars_1h)
        self.assertIn("BarLabel", df_intra.columns)
        self.assertEqual(df_intra["BarLabel"].iloc[0], "2026-11-18 09:00")

        tv_html = dl.build_tradingview_widget_html("bbri.jk\"<x>", interval="4H", height=720, theme="dark")
        self.assertIn('"symbol": "IDX:BBRI"', tv_html)
        self.assertIn('"interval": "240"', tv_html)
        self.assertIn('"hide_side_toolbar": false', tv_html)
        self.assertNotIn("<x>", tv_html)

    def test_terminal_rail_flow_meter_and_keystats(self) -> None:
        wl = [{"ticker": "ADRO", "name": "Alamtri Resources", "sector": "Energy", "buy_below": 2400, "sell_above": 2900, "stop_loss": 2100}]
        quotes = {"ADRO": {"close": 2360.0, "change_pct": -0.42, "vol_ratio_20d": 1.25, "rsi": 44.0, "ma20": 2410.0}}
        hits = [{"ticker": "INCO", "sector": "Tambang", "close": 3560.0, "change_pct": 2.1, "setups": ["bull_flag"]}]
        analyzed = [{"ticker": "ADRO", "company_name": "Alamtri Resources Tbk", "rating": "OVERWEIGHT", "price": 2360.0}]

        rail_wl = dl.build_watchlist_rail_items(wl, quotes=quotes, scanner_hits=hits, analyzed_tickers=analyzed, mode="watchlist")
        self.assertEqual(len(rail_wl), 1)
        self.assertEqual(rail_wl[0]["ticker"], "ADRO")
        self.assertTrue(rail_wl[0]["is_analyzed"])
        self.assertEqual(rail_wl[0]["badge"], "OVERWEIGHT")

        rail_sc = dl.build_watchlist_rail_items(wl, quotes=quotes, scanner_hits=hits, analyzed_tickers=analyzed, mode="scanner")
        self.assertEqual(rail_sc[0]["ticker"], "INCO")

        acc = dl.compute_flow_meter_score(
            {"flow_diagnosis": "Akumulasi Institusi", "vol_ratio_20d": 1.6},
            {"price": 3100.0, "sma_20": 2980.0, "change_1d": 2.4, "rsi_14": 61.0},
        )
        dist = dl.compute_flow_meter_score(
            {"flow_diagnosis": "Distribusi Kuat", "vol_ratio_20d": 1.7},
            {"price": 320.0, "sma_20": 345.0, "change_1d": -3.03, "rsi_14": 34.0},
        )
        self.assertGreater(acc["score"], 60.0)
        self.assertEqual(acc["tone"], "green")
        self.assertLess(dist["score"], 40.0)
        self.assertEqual(dist["tone"], "red")

        ks = dict(dl.build_keystats_pairs({"rsi_14": 51.2, "sma_20": 3050.0}, {"pe": 8.4, "pbv": 1.62}))
        self.assertEqual(ks["P/E Ratio (TTM)"], "8.40x")
        self.assertEqual(ks["SMA 20"], "Rp 3,050")

    def test_analyze_market_structure_swings_bos_choch_ob_fvg(self) -> None:
        # Synthetic bullish staircase (H -> L -> BOS -> HH -> HL -> BOS with +FVG/+OB) then Bearish CHoCH
        prices = [
            1000, 1020, 1050, 1030, 1010,  # H at idx 2 (1050)
            990, 970, 990, 1010,           # L at idx 6 (970)
            1070, 1120, 1160, 1130, 1100,  # Bullish BOS above 1050 + HH at idx 11 (1160)
            1060, 1040, 1065, 1090,        # HL at idx 15 (1040 > 970)
            1180, 1250, 1300, 1270, 1250,  # Second Bullish BOS above 1160 + gap (+FVG)
            1150, 1080, 1010, 1005,        # Sharp breakdown below HL (1040) -> Bearish CHoCH
        ]
        dates = pd.date_range("2026-09-01", periods=len(prices), freq="B")
        records = []
        for idx, (dt, cl) in enumerate(zip(dates, prices)):
            prev_c = prices[idx - 1] if idx > 0 else cl - 5
            op = prev_c
            # Leave clean 3-candle displacement gap around idx 18..20 for +FVG
            if idx == 18:
                hi, lo = cl + 4, op - 4
            elif idx == 20:
                hi, lo = cl + 8, cl - 15  # Low(20)=1285 > High(18)=1184 -> +FVG
            else:
                hi = max(op, cl) + 8
                lo = min(op, cl) - 8
            records.append({"Date": dt.strftime("%Y-%m-%d"), "Open": float(op), "High": float(hi), "Low": float(lo), "Close": float(cl), "Volume": 1_000_000})

        df_ind = dl.prepare_ohlcv_indicators(records)
        smc = dl.analyze_market_structure(df_ind, pivot_span=2)
        self.assertTrue(smc["available"])

        tags = [s["tag"] for s in smc["swings"]]
        self.assertIn("H", tags)
        self.assertIn("L", tags)
        self.assertIn("HH", tags)
        self.assertIn("HL", tags)

        brk_types = [(b["type"], b["direction"]) for b in smc["breaks"]]
        self.assertIn(("BOS", "bullish"), brk_types)
        self.assertIn(("CHoCH", "bearish"), brk_types)
        self.assertEqual(smc["trend_bias"], "bearish")

        # Bearish OB before the CHoCH drop and earlier unmitigated +FVG / -FVG
        self.assertGreaterEqual(len(smc["order_blocks"]) + len(smc["fvgs"]), 1)

        app_src = (Path(__file__).resolve().parent.parent / "dashboard" / "app.py").read_text(encoding="utf-8")
        ast.parse(app_src)
        self.assertIn("analyze_market_structure", app_src)
        self.assertNotIn("jump_ticker_form", app_src)

    def test_yahoo_meta_live_candle_and_merge(self) -> None:
        from datetime import timezone as _tz

        fri_ts = int(datetime(2026, 12, 11, 9, 0, tzinfo=_tz.utc).timestamp())  # 16:00 WIB
        mon_ts = int(datetime(2026, 12, 14, 2, 28, tzinfo=_tz.utc).timestamp())  # 09:28 WIB
        # Yahoo leaves Monday close=None while reporting live session price in `meta`
        payload_1d = {
            "chart": {
                "result": [
                    {
                        "meta": {
                            "regularMarketTime": mon_ts,
                            "regularMarketPrice": 3180.0,
                            "regularMarketDayHigh": 3210.0,
                            "regularMarketDayLow": 3140.0,
                            "regularMarketVolume": 12_500_000,
                        },
                        "timestamp": [fri_ts, mon_ts],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [3100.0, 3150.0],
                                    "high": [3140.0, None],
                                    "low": [3080.0, None],
                                    "close": [3120.0, None],
                                    "volume": [50_000_000, None],
                                }
                            ]
                        },
                    }
                ]
            }
        }
        bars_1d = dl.parse_yahoo_chart_payload(payload_1d, interval="1D")
        self.assertEqual([b["Date"] for b in bars_1d], ["2026-12-11", "2026-12-14"])
        self.assertEqual(bars_1d[-1]["Open"], 3150.0)
        self.assertEqual(bars_1d[-1]["High"], 3210.0)
        self.assertEqual(bars_1d[-1]["Low"], 3140.0)
        self.assertEqual(bars_1d[-1]["Close"], 3180.0)
        self.assertEqual(bars_1d[-1]["Volume"], 12_500_000.0)

        bars_5m = dl.parse_yahoo_chart_payload(payload_1d, interval="5m")
        self.assertEqual(bars_5m[-1]["Date"], "2026-12-14 09:25")
        self.assertEqual(bars_5m[-1]["Close"], 3180.0)

        merged = dl.merge_ohlcv_records(
            [{"Date": "2026-12-11", "Open": 3100.0, "High": 3140.0, "Low": 3080.0, "Close": 3120.0}],
            bars_1d,
        )
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[-1]["Date"], "2026-12-14")
        self.assertEqual(merged[-1]["Close"], 3180.0)


class TelegramDashboardLinkTest(unittest.TestCase):
    def test_reply_markup_helpers(self) -> None:
        self.assertIsNone(iq.build_dashboard_url(None, "BBRI"))
        self.assertIsNone(iq.build_dashboard_reply_markup("  ", "BBRI"))
        self.assertIsNone(iq.build_dashboard_reply_markup("not-a-url", "BBRI"))

        markup = iq.build_dashboard_reply_markup("https://idx-app.streamlit.app", "bbri.jk")
        self.assertEqual(
            markup,
            {"inline_keyboard": [[{"text": "Open full analysis", "url": "https://idx-app.streamlit.app?ticker=BBRI"}]]},
        )
        scan_markup = iq.build_dashboard_reply_markup("https://idx-app.streamlit.app", None)
        self.assertEqual(
            scan_markup,
            {"inline_keyboard": [[{"text": "Open full analysis", "url": "https://idx-app.streamlit.app"}]]},
        )

    def test_send_telegram_attaches_button_only_to_final_chunk(self) -> None:
        long_msg = ("Line " + ("X" * 90) + "\n") * 60  # > 4000 chars -> 2 chunks
        sent_payloads: list[dict] = []

        class _Resp:
            def __init__(self, code: int = 200, body: dict | None = None) -> None:
                self.status_code = code
                self.ok = 200 <= code < 300
                self._body = body or {"ok": True}
                self.text = json.dumps(self._body)

            def json(self) -> dict:
                return self._body

        def fake_post(url: str, json: dict, timeout: int) -> _Resp:  # noqa: A002
            sent_payloads.append(json)
            return _Resp(200)

        markup = iq.build_dashboard_reply_markup("https://idx-app.streamlit.app", "BBRI")
        with patch("requests.post", side_effect=fake_post):
            iq.send_telegram(long_msg, "tok", "123", reply_markup=markup)

        self.assertGreaterEqual(len(sent_payloads), 2)
        for p in sent_payloads[:-1]:
            self.assertNotIn("reply_markup", p)
        self.assertEqual(sent_payloads[-1]["reply_markup"], markup)

        # Without DASHBOARD_URL (reply_markup=None), payloads contain no reply_markup at all
        sent_payloads.clear()
        with patch("requests.post", side_effect=fake_post):
            iq.send_telegram(long_msg, "tok", "123")
        for p in sent_payloads:
            self.assertNotIn("reply_markup", p)

        # Markdown parse 400 fallback preserves reply_markup on plain-text resend
        fallback_calls: list[dict] = []

        def fake_post_400_then_200(url: str, json: dict, timeout: int) -> _Resp:  # noqa: A002
            fallback_calls.append(json)
            if len(fallback_calls) == 1:
                return _Resp(400, {"ok": False, "description": "Bad Request: can't parse entities"})
            return _Resp(200)

        with patch("requests.post", side_effect=fake_post_400_then_200):
            iq.send_telegram("*BBRI* plan", "tok", "123", reply_markup=markup)
        self.assertEqual(len(fallback_calls), 2)
        self.assertNotIn("parse_mode", fallback_calls[1])
        self.assertEqual(fallback_calls[1]["reply_markup"], markup)


class WorkflowYamlValidationTest(unittest.TestCase):
    def test_all_workflows_parse_and_dispatchable_ones_have_workflow_dispatch(self) -> None:
        wf_dir = Path(__file__).resolve().parent.parent / ".github" / "workflows"
        wf_files = sorted(wf_dir.glob("*.yml"))
        self.assertGreaterEqual(len(wf_files), 6)

        parsed = {}
        for wf in wf_files:
            doc = yaml.safe_load(wf.read_text(encoding="utf-8"))
            self.assertIsInstance(doc, dict, f"{wf.name} did not parse to a mapping")
            parsed[wf.name] = doc

        for name in ("deep_agent.yml", "scanner.yml", "morning_brief.yml", "price_sentry.yml", "paper_trade.yml"):
            self.assertIn(name, parsed)
            triggers = parsed[name].get("on") or parsed[name].get(True) or {}
            self.assertIn("workflow_dispatch", triggers, f"{name} missing workflow_dispatch trigger")


class StrategyFrameworkAndLevelsTest(unittest.TestCase):
    def _sample_df(self, n: int = 80) -> pd.DataFrame:
        dates = pd.date_range("2026-01-01", periods=n, freq="B")
        highs: list[float] = []
        lows: list[float] = []
        closes: list[float] = []
        vols: list[float] = []
        for i in range(n):
            # Create clear swing peak at idx 20 (High=1200) and swing low at idx 35 (Low=900)
            if 15 <= i <= 25:
                base = 1100.0 + (20 - abs(i - 20)) * 15.0
            elif 30 <= i <= 40:
                base = 980.0 - (16 - abs(i - 35)) * 5.0
            else:
                base = 1020.0 + (i % 5) * 4.0
            closes.append(base)
            highs.append(base + (25.0 if i == 20 else 10.0))
            lows.append(base - (25.0 if i == 35 else 10.0))
            vols.append(2_000_000.0 if i == n - 1 else 1_000_000.0)
        return pd.DataFrame(
            {
                "Date": dates.strftime("%Y-%m-%d"),
                "Open": closes,
                "High": highs,
                "Low": lows,
                "Close": closes,
                "Volume": vols,
            }
        )

    def test_vectorized_levels_and_strict_no_lookahead(self) -> None:
        df = self._sample_df(80)
        atr = sl.compute_atr(df, period=14)
        rsi = sl.compute_rsi(df["Close"], period=14)
        h20 = sl.high_20d(df, include_current=False)
        h55 = sl.high_55d(df, include_current=False)
        vr = sl.volume_ratio(df, window=20, include_current=False)
        sh = sl.swing_highs(df, pivot_bars=3)
        slo = sl.swing_lows(df, pivot_bars=3)

        self.assertEqual(len(atr), 80)
        self.assertTrue(pd.notna(atr.iloc[-1]) and float(atr.iloc[-1]) > 0)
        self.assertTrue(pd.notna(rsi.iloc[-1]) and 0.0 <= float(rsi.iloc[-1]) <= 100.0)
        self.assertTrue(pd.notna(h20.iloc[-1]))
        self.assertTrue(pd.notna(h55.iloc[-1]))
        self.assertAlmostEqual(float(vr.iloc[-1]), 2.0, places=4)

        # 3-bar pivot peak at idx 20 MUST NOT appear at idx 20..22, MUST appear on confirmation bar idx 23
        self.assertTrue(pd.isna(sh.iloc[20]))
        self.assertTrue(pd.isna(sh.iloc[22]))
        self.assertEqual(float(sh.iloc[23]), float(df["High"].iloc[20]))

        # 3-bar pivot low at idx 35 MUST appear on confirmation bar idx 38
        self.assertTrue(pd.isna(slo.iloc[37]))
        self.assertEqual(float(slo.iloc[38]), float(df["Low"].iloc[35]))

        sr = sl.nearest_support_resistance(df, price=1025.0, pivot_bars=3, lookback=80)
        self.assertIsNotNone(sr["support"])
        self.assertIsNotNone(sr["resistance"])
        self.assertLess(sr["support"], 1025.0)
        self.assertGreater(sr["resistance"], 1025.0)

        # No-lookahead invariant: mutating bars after T=45 cannot change any indicator/pivot up to T=45
        df_mut = df.copy()
        df_mut.loc[46:, "High"] = 9999.0
        df_mut.loc[46:, "Low"] = 100.0
        df_mut.loc[46:, "Close"] = 5000.0
        df_mut.loc[46:, "Volume"] = 99_000_000.0

        pd.testing.assert_series_equal(sl.swing_highs(df, 3).iloc[:46], sl.swing_highs(df_mut, 3).iloc[:46])
        pd.testing.assert_series_equal(sl.swing_lows(df, 3).iloc[:46], sl.swing_lows(df_mut, 3).iloc[:46])
        pd.testing.assert_series_equal(sl.compute_atr(df, 14).iloc[:46], sl.compute_atr(df_mut, 14).iloc[:46])
        pd.testing.assert_series_equal(sl.compute_rsi(df["Close"], 14).iloc[:46], sl.compute_rsi(df_mut["Close"], 14).iloc[:46])
        pd.testing.assert_series_equal(sl.high_20d(df).iloc[:46], sl.high_20d(df_mut).iloc[:46])

    def test_build_normalized_signal_enforces_idx_ticks_and_rr(self) -> None:
        sig = sb.build_normalized_signal(
            strategy="demo_strat",
            display_name="Demo Strategy",
            entry_low=3013.0,
            entry_high=3047.0,
            stop_loss=2884.0,
            target_price=3363.0,
            current_price=3030.0,
            atr=60.0,
            rationale=["Close berada di atas SMA50"],
            invalidation="Tutup di bawah Rp 2,880",
            max_holding_days=10,
            secondary_target_price=3517.0,
        )
        # 3000..4999 uses Rp 10 IDX tick
        self.assertEqual(sig.entry_low, 3010.0)
        self.assertEqual(sig.entry_high, 3050.0)
        self.assertEqual(sig.stop_loss, 2880.0)
        self.assertEqual(sig.target_price, 3360.0)
        self.assertEqual(sig.secondary_target_price, 3520.0)
        self.assertLess(sig.stop_loss, sig.entry_low)
        self.assertGreater(sig.target_price, sig.entry_high)
        self.assertGreater(sig.risk_reward_ratio, 1.5)


class StrategiesTest(unittest.TestCase):
    @staticmethod
    def _build_pullback_series(vol_last: float = 550_000.0, overheated: bool = False, downtrend: bool = False) -> pd.DataFrame:
        # Build 235 daily bars: gentle steady climb then clear swing peak & swing low then controlled pullback to SMA20/SMA50
        n = 235
        dates = pd.date_range("2025-11-01", periods=n, freq="B")
        closes: list[float] = []
        highs: list[float] = []
        lows: list[float] = []
        vols: list[float] = []
        for i in range(n):
            if downtrend and i >= 190:
                c = 1520.0 - (i - 190) * 14.0
            elif i < 185:
                c = 1000.0 + i * 2.5
            elif i < 205:
                # Higher low pivot at idx 200 (~1500, Low=1485)
                offset = {198: 55, 199: 48, 200: 40, 201: 49, 202: 58}.get(i, (i - 185) * 3.5)
                c = 1460.0 + offset
            elif i < 224:
                # Rally to clear higher swing high around idx 218 (~1760)
                if i <= 218:
                    c = 1515.0 + (i - 205) * 19.0
                else:
                    c = 1762.0 - (i - 218) * 24.0
            else:
                # Controlled pullback into SMA20/SMA50 zone (~1570..1615) with RSI 40..55
                if overheated:
                    c = 1650.0 + (i - 224) * 20.0
                else:
                    step = [1655.0, 1645.0, 1635.0, 1626.0, 1618.0, 1612.0, 1607.0, 1603.0, 1600.0, 1598.0, 1597.0]
                    c = step[i - 224]

            spread = 10.0
            closes.append(c)
            hi = c + (20.0 if i == 218 else spread)
            lo = c - (15.0 if i == 200 else spread)
            highs.append(hi)
            lows.append(lo)
            vols.append(vol_last if i >= n - 4 else 1_000_000.0)

        return pd.DataFrame(
            {
                "Date": dates.strftime("%Y-%m-%d"),
                "Open": closes,
                "High": highs,
                "Low": lows,
                "Close": closes,
                "Volume": vols,
            }
        )

    @staticmethod
    def _build_breakout_series(
        last_close: float = 2030.0,
        last_vol: float = 2_200_000.0,
        below_sma200: bool = False,
    ) -> pd.DataFrame:
        n = 230
        dates = pd.date_range("2025-11-01", periods=n, freq="B")
        closes: list[float] = []
        highs: list[float] = []
        lows: list[float] = []
        vols: list[float] = []
        for i in range(n):
            if below_sma200 and i >= 180:
                c = 1600.0 - (i - 180) * 6.0
            elif i < 209:
                c = 1400.0 + i * 2.8
            elif i < n - 1:
                # 20-day tight consolidation base around 1965..2005 (prior 20D high = 2015)
                c = 1985.0 + (i % 4) * 5.0
            else:
                c = last_close

            if below_sma200 and i == n - 1:
                c = last_close

            closes.append(c)
            if 209 <= i < n - 1:
                highs.append(2015.0 if i == 220 else 2005.0)
                lows.append(1965.0)
            else:
                highs.append(c + 15.0)
                lows.append(c - 15.0)
            vols.append(last_vol if i == n - 1 else 1_000_000.0)

        return pd.DataFrame(
            {
                "Date": dates.strftime("%Y-%m-%d"),
                "Open": closes,
                "High": highs,
                "Low": lows,
                "Close": closes,
                "Volume": vols,
            }
        )

    def test_pullback_in_uptrend_fires_and_respects_filters(self) -> None:
        strat = st_mod.PullbackInUptrend()
        df_ok = self._build_pullback_series(vol_last=550_000.0)
        sig = strat.evaluate(df_ok)
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertEqual(sig.strategy, "pullback_uptrend")
        self.assertLess(sig.stop_loss, sig.entry_low)
        self.assertLessEqual(sig.entry_low, sig.entry_high)
        self.assertGreater(sig.target_price, sig.entry_high)
        self.assertGreaterEqual(sig.risk_reward_ratio, strat.params.min_rr)
        self.assertEqual(int(sig.stop_loss) % iq.idx_tick_size(sig.stop_loss), 0)
        self.assertEqual(int(sig.target_price) % iq.idx_tick_size(sig.target_price), 0)
        self.assertGreaterEqual(len(sig.rationale), 3)
        self.assertIn("SMA50", sig.invalidation)

        # Heavy volume pullback must NOT trigger
        self.assertIsNone(strat.evaluate(self._build_pullback_series(vol_last=2_400_000.0)))
        # Overheated RSI must NOT trigger
        self.assertIsNone(strat.evaluate(self._build_pullback_series(vol_last=550_000.0, overheated=True)))
        # Downtrend below SMA200 must NOT trigger
        self.assertIsNone(strat.evaluate(self._build_pullback_series(vol_last=550_000.0, downtrend=True)))

        # Zero-lookahead check: past bar signal stays identical when final bar crashes
        prep_pb_a = strat.prepare_indicators(df_ok.iloc[:-1].copy())
        df_pb_mut = df_ok.copy()
        df_pb_mut.loc[len(df_pb_mut) - 1, ["Open", "High", "Low", "Close", "Volume"]] = [500.0, 505.0, 490.0, 495.0, 99_000_000.0]
        prep_pb_b = strat.prepare_indicators(df_pb_mut)
        self.assertEqual(strat.evaluate_at(prep_pb_a, len(prep_pb_a) - 1), strat.evaluate_at(prep_pb_b, len(prep_pb_a) - 1))

    def test_breakout_20d_fires_rejects_extension_and_supports_trailing(self) -> None:
        strat = st_mod.Breakout20D()
        df_ok = self._build_breakout_series(last_close=2030.0, last_vol=2_200_000.0)
        sig = strat.evaluate(df_ok)
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertEqual(sig.strategy, "breakout_20d")
        self.assertLess(sig.stop_loss, sig.entry_low)
        self.assertGreater(sig.target_price, sig.entry_high)
        self.assertIsNotNone(sig.secondary_target_price)
        self.assertGreaterEqual(sig.secondary_target_price, sig.target_price)
        self.assertIsNone(sig.trailing_atr_mult)
        self.assertEqual(int(sig.entry_low) % iq.idx_tick_size(sig.entry_low), 0)

        # Trailing mode targets 3R and carries trailing_atr_mult
        strat_trail = st_mod.Breakout20D(st_mod.BreakoutParams(use_trailing_stop=True, trailing_atr_mult=2.5))
        sig_trail = strat_trail.evaluate(df_ok)
        self.assertIsNotNone(sig_trail)
        assert sig_trail is not None
        self.assertEqual(sig_trail.trailing_atr_mult, 2.5)
        self.assertGreaterEqual(sig_trail.target_price, sig.target_price)

        # Extended breakout (> 1.0 ATR above prior 20D high) -> rejected
        self.assertIsNone(strat.evaluate(self._build_breakout_series(last_close=2250.0, last_vol=2_500_000.0)))
        # Low volume breakout (< 1.5x avg) -> rejected
        self.assertIsNone(strat.evaluate(self._build_breakout_series(last_close=2030.0, last_vol=1_100_000.0)))
        # Below SMA200 -> rejected
        self.assertIsNone(strat.evaluate(self._build_breakout_series(last_close=1350.0, last_vol=2_500_000.0, below_sma200=True)))

        # Zero-lookahead check: past bar signal stays identical when future bars are altered
        prep_a = strat.prepare_indicators(df_ok.iloc[:-1].copy())
        # Append a massive crash bar after index len-2 -> signal at len-2 is untouched
        df_future = pd.concat([df_ok.iloc[:-1], df_ok.iloc[-1:]], ignore_index=True)
        df_future.loc[len(df_future) - 1, ["Open", "High", "Low", "Close", "Volume"]] = [500.0, 505.0, 490.0, 495.0, 99_000_000.0]
        prep_b = strat.prepare_indicators(df_future)
        self.assertEqual(strat.evaluate_at(prep_a, len(prep_a) - 1), strat.evaluate_at(prep_b, len(prep_a) - 1))

        self.assertEqual(len(st_mod.get_registered_strategies()), 2)
        self.assertEqual(st_mod.resolve_strategies("pullback")[0].name, "pullback_uptrend")
        self.assertEqual(st_mod.resolve_strategies("breakout")[0].name, "breakout_20d")


class _ScriptedStrategy(sb.Strategy):
    """Test helper strategy firing deterministically on explicitly scripted bar dates."""

    name = "scripted_test"
    display_name = "Scripted Test"

    def __init__(self, triggers: dict[str, dict[str, float]], max_holding_days: int = 5) -> None:
        self.triggers = triggers
        self.max_holding_days = max_holding_days

    def evaluate_at(self, prepared_df: pd.DataFrame, idx: int) -> sb.Signal | None:
        if idx < 0 or idx >= len(prepared_df):
            return None
        row = prepared_df.iloc[idx]
        dt = str(row["Date"])[:10] if "Date" in prepared_df.columns else str(prepared_df.index[idx])[:10]
        spec = self.triggers.get(dt)
        if not spec:
            return None
        return sb.build_normalized_signal(
            strategy=self.name,
            display_name=self.display_name,
            entry_low=spec["entry_low"],
            entry_high=spec["entry_high"],
            stop_loss=spec["stop_loss"],
            target_price=spec["target_price"],
            current_price=float(row["Close"]),
            atr=20.0,
            rationale=["Scripted signal"],
            invalidation="Tutup di bawah stop",
            max_holding_days=self.max_holding_days,
        )


class BacktestEngineTest(unittest.TestCase):
    @staticmethod
    def _make_df(rows: list[tuple[str, float, float, float, float, float]]) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"Date": d, "Open": o, "High": h, "Low": l, "Close": c, "Volume": v}
                for d, o, h, l, c, v in rows
            ]
        )

    def test_t_plus_1_open_filter_fees_lots_stop_first_and_gap_fill(self) -> None:
        # 1. Exact fee math & target exit with 0 slippage
        # Signal on D0 (2026-01-02), Open D1 = 1000 <= entry_high (1010) -> fills 1000
        # Stop = 950 (risk/sh = 50 + 1000*0.0015 + 950*0.0025 = 53.875).
        # Max risk on 100M @ 1% = 1,000,000 -> lots_risk = floor(1,000,000 / 5387.5) = 185 lots.
        # Max pos 25% = 25,000,000 @ cost/lot (100,150) = 249 lots. So lots = 185 (18,500 shares).
        # Exits on D2 at target = 1100.
        df_fee = self._make_df([
            ("2026-01-02", 1000.0, 1010.0, 990.0, 1000.0, 1_000_000.0),
            ("2026-01-05", 1000.0, 1040.0, 990.0, 1020.0, 1_000_000.0),
            ("2026-01-06", 1030.0, 1120.0, 1020.0, 1110.0, 1_000_000.0),
            ("2026-01-07", 1110.0, 1120.0, 1100.0, 1110.0, 1_000_000.0),
        ])
        strat_fee = _ScriptedStrategy({
            "2026-01-02": {"entry_low": 990.0, "entry_high": 1010.0, "stop_loss": 950.0, "target_price": 1100.0}
        })
        cfg0 = bt.BacktestConfig(slippage_ticks=0, enable_ara_arb=False)
        res = bt.run_walk_forward([strat_fee], {"BBRI": df_fee}, config=cfg0)
        self.assertEqual(res["trade_count"], 1)
        tr = res["trades"][0]
        self.assertEqual(tr["signal_date"], "2026-01-02")
        self.assertEqual(tr["entry_date"], "2026-01-05")
        self.assertEqual(tr["exit_date"], "2026-01-06")
        self.assertEqual(tr["lots"], 185)
        self.assertEqual(tr["shares"], 18_500)
        self.assertAlmostEqual(tr["buy_fee_idr"], 18_500 * 1000.0 * 0.0015, places=2)
        self.assertAlmostEqual(tr["sell_fee_idr"], 18_500 * 1100.0 * 0.0025, places=2)
        expected_pnl = (18_500 * 1100.0 * (1 - 0.0025)) - (18_500 * 1000.0 * (1 + 0.0015))
        self.assertAlmostEqual(tr["net_pnl_idr"], expected_pnl, places=1)
        self.assertEqual(tr["exit_reason"], "target")

        # 2. Entry skipped when T+1 Open > entry_high
        df_skip = self._make_df([
            ("2026-01-02", 1000.0, 1010.0, 990.0, 1000.0, 1_000_000.0),
            ("2026-01-05", 1050.0, 1120.0, 1040.0, 1110.0, 1_000_000.0),
            ("2026-01-06", 1110.0, 1120.0, 1100.0, 1110.0, 1_000_000.0),
        ])
        res_skip = bt.run_walk_forward([strat_fee], {"BBRI": df_skip}, config=cfg0)
        self.assertEqual(res_skip["trade_count"], 0)
        self.assertEqual(res_skip["skipped_signals"], 1)

        # 3. Stop-first on wide bar touching both stop and target + gap-down open fill below stop
        df_stop_first = self._make_df([
            ("2026-01-02", 1000.0, 1010.0, 990.0, 1000.0, 1_000_000.0),
            ("2026-01-05", 1000.0, 1150.0, 920.0, 1120.0, 1_000_000.0),  # touches BOTH 950 stop and 1100 target!
            ("2026-01-06", 1120.0, 1130.0, 1110.0, 1120.0, 1_000_000.0),
        ])
        res_sf = bt.run_walk_forward([strat_fee], {"BBRI": df_stop_first}, config=cfg0)
        self.assertEqual(res_sf["trade_count"], 1)
        self.assertEqual(res_sf["trades"][0]["exit_reason"], "stop")
        self.assertEqual(res_sf["trades"][0]["exit_price"], 950.0)

        # 4. Overnight gap down below stop fills at Open (880), NOT at stop (950)
        df_gap = self._make_df([
            ("2026-01-02", 1000.0, 1010.0, 990.0, 1000.0, 1_000_000.0),
            ("2026-01-05", 1000.0, 1010.0, 980.0, 990.0, 1_000_000.0),
            ("2026-01-06", 880.0, 900.0, 860.0, 890.0, 1_000_000.0),
            ("2026-01-07", 890.0, 900.0, 880.0, 890.0, 1_000_000.0),
        ])
        res_gap = bt.run_walk_forward([strat_fee], {"BBRI": df_gap}, config=cfg0)
        self.assertEqual(res_gap["trades"][0]["exit_reason"], "gap_stop")
        self.assertEqual(res_gap["trades"][0]["exit_price"], 880.0)

    def test_ara_arb_locks_one_position_per_ticker_and_time_stop(self) -> None:
        # ARB lock on 2026-01-06 (prev close=1000 -> ARB=750, O=H=L=C=750) prevents exit until 2026-01-07 Open (700)
        strat = _ScriptedStrategy({
            "2026-01-02": {"entry_low": 990.0, "entry_high": 1010.0, "stop_loss": 950.0, "target_price": 1200.0},
            "2026-01-05": {"entry_low": 990.0, "entry_high": 1010.0, "stop_loss": 950.0, "target_price": 1200.0},
        }, max_holding_days=3)
        df_arb = self._make_df([
            ("2026-01-02", 1000.0, 1010.0, 990.0, 1000.0, 1_000_000.0),
            ("2026-01-05", 1000.0, 1015.0, 985.0, 1000.0, 1_000_000.0),  # enters; max 1 pos ignores 01-05 signal
            ("2026-01-06", 750.0, 750.0, 750.0, 750.0, 10_000.0),        # -25% ARB lock! Cannot sell
            ("2026-01-07", 700.0, 720.0, 695.0, 710.0, 1_000_000.0),     # ARB opens -> forced exit at Open 700
        ])
        cfg = bt.BacktestConfig(slippage_ticks=0, enable_ara_arb=True)
        res = bt.run_walk_forward([strat], {"BBRI": df_arb}, config=cfg)
        self.assertEqual(res["trade_count"], 1)
        self.assertEqual(res["trades"][0]["exit_date"], "2026-01-07")
        self.assertEqual(res["trades"][0]["exit_price"], 700.0)
        self.assertEqual(res["trades"][0]["exit_reason"], "arb_unlock_stop")

        # ARA lock on entry morning skips entry; Time stop triggers on day N if neither stop nor target hit
        strat_ts = _ScriptedStrategy({
            "2026-01-02": {"entry_low": 990.0, "entry_high": 1260.0, "stop_loss": 950.0, "target_price": 1350.0},
            "2026-01-06": {"entry_low": 990.0, "entry_high": 1020.0, "stop_loss": 950.0, "target_price": 1200.0},
        }, max_holding_days=2)
        df_ts = self._make_df([
            ("2026-01-02", 1000.0, 1005.0, 995.0, 1000.0, 1_000_000.0),
            ("2026-01-05", 1250.0, 1250.0, 1250.0, 1250.0, 10_000.0),    # +25% ARA lock -> entry skipped
            ("2026-01-06", 1000.0, 1005.0, 995.0, 1000.0, 1_000_000.0),  # 2nd signal on 01-06
            ("2026-01-07", 1000.0, 1020.0, 990.0, 1010.0, 1_000_000.0),  # hold day 1
            ("2026-01-08", 1010.0, 1030.0, 995.0, 1025.0, 1_000_000.0),  # hold day 2 -> time_stop @ Close 1025
        ])
        res_ts = bt.run_walk_forward([strat_ts], {"BBRI": df_ts}, config=cfg)
        self.assertEqual(res_ts["trade_count"], 1)
        self.assertEqual(res_ts["trades"][0]["exit_reason"], "time_stop")
        self.assertEqual(res_ts["trades"][0]["exit_price"], 1025.0)
        self.assertEqual(res_ts["trades"][0]["holding_days"], 2)

    def test_is_oos_split_cache_json_and_parameter_sweep(self) -> None:
        df_brk = StrategiesTest._build_breakout_series(last_close=2030.0, last_vol=2_200_000.0)
        # Re-use Strategy signal via scripted dates inside both IS and OOS windows
        dates = df_brk["Date"].tolist()
        # With 230 rows -> warmup=200 -> active_dates = dates[200:] (30 bars), 60% IS = dates[200:218], 40% OOS = dates[218:]
        strat = _ScriptedStrategy({
            dates[202]: {"entry_low": 1900.0, "entry_high": 2050.0, "stop_loss": 1850.0, "target_price": 2200.0},
            dates[220]: {"entry_low": 1900.0, "entry_high": 2050.0, "stop_loss": 1850.0, "target_price": 2200.0},
        }, max_holding_days=3)

        report = bt.run_backtest([strat], {"BBCA": df_brk}, universe="IDX80", strategy_key="scripted_test")
        self.assertFalse(report["is_tuned"])
        self.assertTrue(report["in_sample"]["low_sample_warning"])
        self.assertGreaterEqual(report["in_sample"]["trade_count"], 1)
        self.assertGreaterEqual(report["out_of_sample"]["trade_count"], 1)
        md = bt.format_backtest_markdown(report)
        self.assertIn("In-Sample (60%)", md)
        self.assertIn("Out-of-Sample (40%)", md)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Test disk cache fetcher called once, second load reads from CSV cache without calling fetcher
            fetch_calls = 0

            def fake_fetch(tickers: list[str], period: str) -> dict[str, pd.DataFrame]:
                nonlocal fetch_calls
                fetch_calls += 1
                return {t: df_brk for t in tickers}

            f1 = bt.load_cached_frames(["BBCA"], period="2y", cache_dir=tmp_path / "cache", fetcher=fake_fetch)
            f2 = bt.load_cached_frames(["BBCA"], period="2y", cache_dir=tmp_path / "cache", fetcher=fake_fetch)
            self.assertEqual(fetch_calls, 1)
            self.assertEqual(len(f1["BBCA"]), len(f2["BBCA"]))

            # Save backtest JSON & load_latest_backtest_stats
            data_dir = tmp_path / "data"
            saved_path = bt.save_backtest_json(report, data_dir=data_dir, run_date="2026-12-14")
            self.assertTrue(saved_path.exists())
            loaded = bt.load_latest_backtest_stats("scripted_test", data_dir=data_dir)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded["split_label"], "out_of_sample")

            # Parameter sweep marks output as tuned & tuned results are skipped by default in agent lookup
            sweep_rep = bt.run_parameter_sweep(st_mod.Breakout20D(), {"BBCA": df_brk}, universe="IDX80")
            self.assertTrue(sweep_rep["is_tuned"])
            self.assertIn("TUNED DATA WARNING", bt.format_backtest_markdown(sweep_rep))


class DeepAgentStrategyIntegrationTest(unittest.TestCase):
    def test_strategy_node_selection_no_setup_and_gemini_veto(self) -> None:
        df_brk = StrategiesTest._build_breakout_series(last_close=2030.0, last_vol=2_200_000.0)
        records = df_brk.to_dict(orient="records")

        # 1. strategy_node fires Breakout20D on breakout series
        state_in: da.AgentState = {"ticker": "BBRI", "symbol": "BBRI.JK", "ohlcv_records": records}
        s_out = da.strategy_node(state_in)
        self.assertEqual(len(s_out["strategy_signals"]), 1)
        self.assertEqual(s_out["selected_signal"]["strategy"], "breakout_20d")

        # 2. Multi-signal tie-break: picks best backtested expectancy over raw R:R
        sig_pb = {
            "strategy": "pullback_uptrend",
            "display_name": "Pullback in Uptrend",
            "entry_low": 2000.0,
            "entry_high": 2020.0,
            "stop_loss": 1900.0,
            "target_price": 2250.0,
            "risk_reward_ratio": 2.27,
            "rationale": ["Pullback valid"],
            "invalidation": "Tutup < 1900",
            "max_holding_days": 10,
        }
        sig_brk = {
            "strategy": "breakout_20d",
            "display_name": "Breakout 20D",
            "entry_low": 2010.0,
            "entry_high": 2030.0,
            "stop_loss": 1920.0,
            "target_price": 2300.0,
            "risk_reward_ratio": 2.8,
            "rationale": ["Breakout 20D valid"],
            "invalidation": "Tutup < 1920",
            "max_holding_days": 15,
        }
        bt_map = {
            "pullback_uptrend": {"strategy": "pullback_uptrend", "trade_count": 42, "win_rate_pct": 55.0, "avg_r": 0.42, "expectancy_r": 0.42, "split_label": "out_of_sample", "low_sample_warning": False},
            "breakout_20d": {"strategy": "breakout_20d", "trade_count": 35, "win_rate_pct": 38.0, "avg_r": 0.08, "expectancy_r": 0.08, "split_label": "out_of_sample", "low_sample_warning": False},
        }
        best_sig, best_bt = da.select_best_signal([sig_pb, sig_brk], bt_map)
        self.assertEqual(best_sig["strategy"], "pullback_uptrend")
        self.assertEqual(best_bt["trade_count"], 42)
        # Without backtest JSON -> picks highest R:R
        best_no_bt, _ = da.select_best_signal([sig_pb, sig_brk], {})
        self.assertEqual(best_no_bt["strategy"], "breakout_20d")

        # 3. Gemini commentary & veto: levels NEVER change, veto downgrades rating
        fake_gemini_veto = json.dumps({
            "explanation": "Breakout terdeteksi namun terdapat risiko penghentian perdagangan.",
            "key_catalyst": "Volume tinggi 2.2x rata-rata.",
            "primary_risk": "Status UMA dari bursa.",
            "veto": True,
            "veto_reason": "Saham masuk radar UMA / Suspensi bursa.",
        })
        prop_state: da.AgentState = {
            "ticker": "BBRI",
            "symbol": "BBRI.JK",
            "company_name": "Bank Rakyat Indonesia",
            "sector": "Perbankan",
            "ohlcv_records": records,
            "technical": {"price": 2030.0, "atr_14": 30.0, "sma_20": 1990.0, "sma_50": 1950.0, "sma_200": 1700.0, "rsi_14": 62.0},
            "fundamentals": {"pe": 9.0, "pbv": 1.8},
            "volume_flow": {"vol_ratio_20d": 2.2, "flow_diagnosis": "Akumulasi"},
            "news": [{"title": "BEI Pantau UMA Saham BBRI", "tags": ["UMA/SUSPENSI"]}],
            "bull_thesis": "Katalis laba solid.",
            "bear_thesis": "Risiko suspensi.",
            "strategy_signals": [sig_brk],
            "strategy_backtest": bt_map["pullback_uptrend"],
        }
        with patch.object(da, "call_gemini", return_value=fake_gemini_veto):
            tp_out = da.trader_proposal_node({**prop_state, "strategy_backtest": {"strategy": "breakout_20d", "trade_count": 40, "win_rate_pct": 52.5, "avg_r": 0.35, "expectancy_r": 0.35, "split_label": "out_of_sample", "low_sample_warning": False}})

        # Strategy levels stay exact (normalized from sig_brk, untouched by Gemini)
        norm_expected = iq.validate_and_normalize_plan(2010.0, 2030.0, 2300.0, 1920.0, current_price=2030.0, atr=30.0)
        self.assertEqual(tp_out["trader_plan"]["target_price"], norm_expected["target_price"])
        self.assertEqual(tp_out["trader_plan"]["stop_loss"], norm_expected["stop_loss"])
        self.assertTrue(tp_out["trader_plan"]["veto"])

        merged_state = {**prop_state, **tp_out}
        tm_out = da.time_machine_node(merged_state)
        merged_state.update(tm_out)

        # Positive expectancy BUY gets downgraded by veto -> HOLD; positive PASS without veto -> BUY
        merged_no_veto = {
            **merged_state,
            "trader_plan": {**merged_state["trader_plan"], "veto": False, "risk_reward_ratio": 2.5},
            "risk_check": {**merged_state["risk_check"], "verdict": "PASS", "live_rr": 2.5},
            "time_machine": {"available": True, "p_target": 0.5, "p_stop": 0.2, "p_neither": 0.3, "avg_r": 0.5, "verdict": "Positif"},
        }
        r_buy, _, _ = da.derive_rule_based_rating(
            merged_no_veto["trader_plan"],
            merged_no_veto["risk_check"],
            merged_no_veto["strategy_backtest"],
            merged_no_veto["time_machine"],
        )
        self.assertEqual(r_buy, "BUY")

        with patch.object(da, "call_gemini", return_value='{"strategic_summary": "Veto risiko membatasi rating."}'), patch.dict(
            da.os.environ, {"GEMINI_API_KEY": "test-key"}
        ):
            pm_out = da.portfolio_manager_node(merged_state)
        self.assertIn(pm_out["portfolio_decision"]["rating"], {"HOLD", "UNDERWEIGHT"})
        merged_state.update(pm_out)

        rep = da.report_assembler_node(merged_state)["report_text"]
        self.assertIn("Breakout 20D", rep)
        self.assertIn("Diuji pada 40 transaksi", rep)
        self.assertIn("Invalidasi:", rep)
        self.assertIn("VETO RISIKO:", rep)

        # Export state includes active_signal & strategy_backtest
        exported_payload = es.build_analysis_payload(merged_state)
        self.assertIsNotNone(exported_payload["active_signal"])
        self.assertIsNotNone(exported_payload["strategy_backtest"])
        self.assertEqual(es.validate_payload(exported_payload), [])

        # 4. No active signal -> "Tidak ada setup aktif", no invented entry/SL/TP, Time Machine skipped, HOLD
        no_sig_state: da.AgentState = {
            **prop_state,
            "news": [],
            "strategy_signals": [],
            "strategy_backtest": None,
            "trigger_hints": ["Breakout 20D: aktif jika tutup di atas Rp 2,050"],
        }
        tp_none = da.trader_proposal_node(no_sig_state)
        self.assertEqual(tp_none["trader_plan"]["action"], "Tidak ada setup aktif")
        self.assertEqual(tp_none["trader_plan"]["entry_mid"], 0.0)
        self.assertEqual(tp_none["trader_plan"]["target_price"], 0.0)
        self.assertEqual(tp_none["trader_plan"]["stop_loss"], 0.0)
        self.assertEqual(tp_none["risk_check"]["verdict"], "BLOCK")

        tm_none = da.time_machine_node({**no_sig_state, **tp_none})
        self.assertFalse(tm_none["time_machine"]["available"])

        with patch.object(da, "call_gemini", side_effect=RuntimeError("offline")):
            pm_none = da.portfolio_manager_node({**no_sig_state, **tp_none, **tm_none})
        self.assertEqual(pm_none["portfolio_decision"]["rating"], "HOLD")

    def test_evidence_gap_guardrails_hold_cap_and_tracked_summaries(self) -> None:
        df_brk = StrategiesTest._build_breakout_series(last_close=2030.0, last_vol=2_200_000.0)
        dates = df_brk["Date"].tolist()
        strat = _ScriptedStrategy({
            dates[202]: {"entry_low": 1900.0, "entry_high": 2050.0, "stop_loss": 1850.0, "target_price": 2200.0},
            dates[220]: {"entry_low": 1900.0, "entry_high": 2050.0, "stop_loss": 1850.0, "target_price": 2200.0},
        }, max_holding_days=3)
        report = bt.run_backtest([strat], {"BBCA": df_brk}, universe="IDX80", strategy_key="scripted_test")

        with tempfile.TemporaryDirectory() as tmp:
            sum_dir = Path(tmp) / "backtest_summaries"
            written = bt.save_backtest_summary(report, summaries_dir=sum_dir)
            self.assertEqual(len(written), 1)
            sum_doc = json.loads(written[0].read_text(encoding="utf-8"))
            self.assertEqual(sum_doc["kind"], "backtest_summary")
            self.assertNotIn("trades", sum_doc["out_of_sample"])
            self.assertNotIn("equity_curve", sum_doc["out_of_sample"])

            # Tuned reports must NOT overwrite tracked summaries
            tuned_rep = dict(report, is_tuned=True)
            self.assertEqual(bt.save_backtest_summary(tuned_rep, summaries_dir=sum_dir), [])

            # Loader reads from tracked summaries directory cleanly with zero data/ dir
            loaded = bt.load_latest_backtest_stats("scripted_test", data_dir=None, summaries_dir=sum_dir)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertTrue(loaded["window_start"])
            self.assertTrue(loaded["window_end"])

        active_plan = {
            "action": "Eksekusi Terencana (Breakout 20D)",
            "strategy": "breakout_20d",
            "strategy_display": "Breakout 20D",
            "has_active_setup": True,
            "is_fallback": False,
            "entry_range": "Rp 2,010 - Rp 2,030",
            "entry_mid": 2020.0,
            "target_price": 2300.0,
            "stop_loss": 1900.0,
            "risk_reward_ratio": 2.33,
            "rationale": ["Close di atas High 20H"],
            "invalidation": "Tutup < 1,900",
            "max_holding_days": 15,
            "veto": False,
        }
        pass_risk = {"verdict": "PASS", "live_rr": 2.33, "lots": 20, "max_risk_pct": 1.0}
        pos_tm = {
            "available": True,
            "replays": 10000,
            "horizon_days": 15,
            "seed": 19,
            "p_target": 0.5,
            "p_stop": 0.2,
            "p_neither": 0.3,
            "p_green": 0.6,
            "avg_r": 0.4,
            "r_target": 2.33,
            "p5_close": 1910.0,
            "median_close": 2100.0,
            "p95_close": 2320.0,
            "verdict": "Positif",
            "notes": [],
        }

        base_state: da.AgentState = {
            "ticker": "BBCA",
            "symbol": "BBCA.JK",
            "company_name": "Bank Central Asia",
            "sector": "Perbankan",
            "technical": {"price": 2020.0, "atr_14": 30.0},
            "fundamentals": {"pe": 20.0, "pbv": 4.0},
            "volume_flow": {"vol_ratio_20d": 1.8, "flow_diagnosis": "Akumulasi"},
            "news": [],
            "bull_thesis": "Bull",
            "bear_thesis": "Bear",
            "trader_plan": active_plan,
            "risk_check": pass_risk,
            "time_machine": pos_tm,
        }

        # Case A: Missing backtest stats -> capped at HOLD & report says "belum teruji"
        r_none, _, _ = da.derive_rule_based_rating(active_plan, pass_risk, None, pos_tm)
        self.assertEqual(r_none, "HOLD")
        rep_none = da.report_assembler_node({**base_state, "strategy_backtest": None, "portfolio_decision": {"rating": r_none}})["report_text"]
        self.assertIn("belum teruji", rep_none)

        # Case B: < 30 trades even with positive expectancy -> capped at HOLD & report says "belum teruji"
        bt_small = {"strategy": "breakout_20d", "trade_count": 14, "win_rate_pct": 57.1, "avg_r": 0.42, "expectancy_r": 0.42, "profit_factor": 2.1, "split_label": "out_of_sample", "window_start": "2025-04-17", "window_end": "2026-12-14"}
        r_small, _, _ = da.derive_rule_based_rating(active_plan, pass_risk, bt_small, pos_tm)
        self.assertEqual(r_small, "HOLD")
        rep_small = da.report_assembler_node({**base_state, "strategy_backtest": bt_small, "portfolio_decision": {"rating": r_small}})["report_text"]
        self.assertIn("belum teruji", rep_small)
        self.assertIn("14 transaksi", rep_small)

        # Case C: >= 30 trades with <= 0 expectancy -> capped at HOLD & report says "ekspektasi negatif" with numbers
        bt_neg = {"strategy": "breakout_20d", "trade_count": 175, "win_rate_pct": 40.6, "avg_r": -0.127, "expectancy_r": -0.127, "profit_factor": 0.73, "split_label": "out_of_sample", "window_start": "2025-04-17", "window_end": "2026-12-14"}
        r_neg, _, _ = da.derive_rule_based_rating(active_plan, pass_risk, bt_neg, pos_tm)
        self.assertEqual(r_neg, "HOLD")
        rep_neg = da.report_assembler_node({**base_state, "strategy_backtest": bt_neg, "portfolio_decision": {"rating": r_neg}})["report_text"]
        self.assertIn("ekspektasi negatif", rep_neg)
        self.assertIn("-0.127R", rep_neg)
        self.assertIn("175 transaksi", rep_neg)


class BacktestDiagnosticsTest(unittest.TestCase):
    def test_gross_vs_net_cost_buckets_mfe_mae_and_random_baseline(self) -> None:
        df_brk = StrategiesTest._build_breakout_series(last_close=2030.0, last_vol=2_200_000.0)
        dates = df_brk["Date"].tolist()
        # Generate multiple scripted entries covering target, stop, time_stop across IS & OOS
        triggers = {
            dates[201]: {"entry_low": 1950.0, "entry_high": 2050.0, "stop_loss": 1900.0, "target_price": 2150.0},
            dates[208]: {"entry_low": 1950.0, "entry_high": 2050.0, "stop_loss": 1920.0, "target_price": 2200.0},
            dates[219]: {"entry_low": 1950.0, "entry_high": 2050.0, "stop_loss": 1900.0, "target_price": 2300.0},
        }
        strat = _ScriptedStrategy(triggers, max_holding_days=3)
        cfg = bt.BacktestConfig(slippage_ticks=1, enable_ara_arb=True)
        wf = bt.run_walk_forward([strat], {"BBCA": df_brk}, config=cfg)
        trades = wf["trades"]
        self.assertGreaterEqual(len(trades), 2)

        # Verify exact additive R identity: gross_r - cost_r == r_multiple
        for tr in trades:
            self.assertAlmostEqual(tr["gross_r"] - tr["cost_r"], tr["r_multiple"], places=4)
            self.assertAlmostEqual(tr["gross_pnl_idr"] - tr["total_cost_friction_idr"], tr["net_pnl_idr"], places=1)
            self.assertGreaterEqual(tr["mfe_r"], 0.0)
            self.assertGreaterEqual(tr["mae_r"], 0.0)
            self.assertGreater(tr["stop_distance_pct"], 0.0)
            self.assertGreater(tr["cost_pct_of_stop"], 0.0)
            self.assertIn(tr["tick_band"], {"500-1999 (Tick Rp 5)", "2000-4999 (Tick Rp 10)"})

        diag = bt.compute_trade_diagnostics(trades, universe_turnover_values=[1e9, 2e9, 3e9, 4e9])
        self.assertEqual(diag["trade_count"], len(trades))
        self.assertAlmostEqual(diag["avg_gross_r"] - diag["avg_cost_r"], diag["avg_net_r"], places=3)
        total_exit_share = sum(v["share_pct"] for v in diag["exit_reasons"].values())
        self.assertAlmostEqual(total_exit_share, 100.0, places=1)
        self.assertEqual(sum(v["count"] for v in diag["by_tick_band"].values()), len(trades))
        self.assertEqual(len(diag["turnover_quartiles"]["buckets"]), 4)

        # Seeded random baseline determinism & suite export
        rb1 = bt.run_random_baseline_for_split(
            st_mod.Breakout20D(),
            {"BBCA": df_brk},
            config=cfg,
            signal_start_date=dates[200],
            signal_end_date=dates[-1],
            raw_signals_emitted=4,
            eligible_bar_count=25,
            strategy_expectancy_r=diag["avg_net_r"],
            n_seeds=5,
            seed_offset=500,
        )
        rb2 = bt.run_random_baseline_for_split(
            st_mod.Breakout20D(),
            {"BBCA": df_brk},
            config=cfg,
            signal_start_date=dates[200],
            signal_end_date=dates[-1],
            raw_signals_emitted=4,
            eligible_bar_count=25,
            strategy_expectancy_r=diag["avg_net_r"],
            n_seeds=5,
            seed_offset=500,
        )
        self.assertEqual(rb1, rb2)
        self.assertEqual(rb1["n_seeds"], 5)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            suite = bt.run_diagnostics_suite(
                [st_mod.PullbackInUptrend(), st_mod.Breakout20D()],
                {"BBCA": df_brk},
                config=cfg,
                universe="IDX80",
                period="2y",
                baseline_seeds=3,
                save_summaries=True,
                summaries_dir=tmp_path / "summaries",
                data_dir=tmp_path / "data",
            )
            diag_path = bt.save_diagnostics_json(suite, data_dir=tmp_path / "data", run_date="2026-12-14")
            self.assertTrue(diag_path.exists())
            md = bt.format_diagnostics_markdown(suite)
            self.assertIn("Gross vs Net Expectancy", md)
            self.assertIn("Exit Reason Breakdown", md)
            self.assertIn("IDX Tick Size Band Breakdown", md)
            self.assertIn("20D Average Turnover Quartile Breakdown", md)
            self.assertIn("Plain-Language Conclusion", md)


if __name__ == "__main__":
    unittest.main()
