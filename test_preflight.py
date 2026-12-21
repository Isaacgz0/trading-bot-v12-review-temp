"""
Run:  python -m unittest test_preflight -v

Tests the revised preflight (unique run folders, stricter timestamp checks, cleanup on every
failure path, notional cap, diagnostics that admit they are not exact fee measurements).
"""
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import v8_validation as V
from preflight_v8 import FAIL, MAX_TEST_NOTIONAL, PASS, WARN, check_edge_report, main, run_preflight
from test_alpaca_adapter import FakeDataClient, ScriptedClient, SimBackedClient, alpaca_style_bars, api_error
from v8_data import AlpacaData
from v8_execution import AlpacaBroker
from v8_sim_broker import FakeClock, SimBroker


class TestPreflight(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

        self.clock = FakeClock()
        self.sim = SimBroker(clock=self.clock)
        self.client = SimBackedClient(self.sim)
        self.broker = AlpacaBroker(self.client)
        self.data = AlpacaData(client=FakeDataClient(alpaca_style_bars(100)), days=10)

    def sleep(self, seconds):
        self.clock.advance(seconds)
        self.sim.tick()

    def run_it(self, **kw):
        lines = []
        checks = run_preflight(self.broker, self.data, self.client, self.dir,
                               clock=self.clock, sleep=self.sleep, emit=lines.append, **kw)
        return {c.name: c for c in checks}, lines

    # ---------- read-only ----------

    def test_read_only_run_places_nothing_and_has_no_failures(self):
        checks, lines = self.run_it()

        self.assertEqual(self.sim.submit_count, 0)
        self.assertFalse([c for c in checks.values() if c.status == FAIL])
        self.assertEqual(checks["BTC/USD tradable"].status, PASS)
        self.assertEqual(checks["Account is flat"].status, PASS)
        self.assertEqual(checks["Market data"].status, PASS)
        self.assertEqual(checks["Edge report"].status, WARN)          # no report yet
        self.assertTrue(any("[ OK ]" in l for l in lines))

    def test_a_failing_asset_lookup_is_a_failure_not_a_pass(self):
        del SimBackedClient.get_asset                                   # the real client always has it
        try:
            checks, _ = self.run_it()
        finally:
            from types import SimpleNamespace
            SimBackedClient.get_asset = lambda self, symbol: SimpleNamespace(
                tradable=True, fractionable=True, min_order_size=2e-9, min_trade_increment=1e-9)

        self.assertEqual(checks["BTC/USD tradable"].status, FAIL)

    def test_bad_credentials_stop_the_run_early(self):
        client = ScriptedClient()
        client.raise_on = {"get_account": api_error(401, "unauthorized")}

        checks = run_preflight(AlpacaBroker(client), self.data, client, self.dir, emit=lambda _: None)

        self.assertEqual(checks[-1].name, "Paper account reachable")
        self.assertEqual(checks[-1].status, FAIL)
        self.assertIn("credentials", checks[-1].detail)

    def test_somewhat_stale_data_is_a_warning(self):
        from datetime import timedelta
        old_end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(hours=5)
        data = AlpacaData(client=FakeDataClient(alpaca_style_bars(100, end=old_end)), days=10)

        checks = run_preflight(self.broker, data, self.client, self.dir, emit=lambda _: None)

        market = [c for c in checks if c.name == "Market data"][0]
        self.assertEqual(market.status, WARN)
        self.assertIn("stale", market.detail)

    def test_no_recent_bars_at_all_is_a_failure(self):
        from datetime import timedelta
        old_end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(hours=30)
        data = AlpacaData(client=FakeDataClient(alpaca_style_bars(100, end=old_end)), days=10)

        checks = run_preflight(self.broker, data, self.client, self.dir, emit=lambda _: None)

        market = [c for c in checks if c.name == "Market data"][0]
        self.assertEqual(market.status, FAIL)

    # ---------- edge report ----------

    def test_edge_report_problems_are_explained(self):
        def write(**kw):
            r = {"verdict": "EDGE_LIKELY", "source": "alpaca", "config_hash": V.model_config_hash(),
                 "generated_utc": datetime.now(timezone.utc).isoformat()}
            r.update(kw)
            (self.dir / "edge_report.json").write_text(json.dumps(r))
            return check_edge_report(self.dir)

        ok = write()
        self.assertEqual(ok.status, PASS)
        self.assertIn("permits trading", ok.detail)

        self.assertIn("source is not recognized", write(source="synthetic").detail)
        self.assertIn("hash does not match", write(config_hash="abc").detail)
        self.assertIn("unknown verdict", write(verdict="MAYBE").detail)
        self.assertIn("No orders permitted", write(verdict="NO_EDGE").detail)

    def test_malformed_edge_reports_fail_instead_of_crashing(self):
        path = self.dir / "edge_report.json"

        path.write_text("{not json")
        self.assertEqual(check_edge_report(self.dir).status, FAIL)

        path.write_text("[1, 2, 3]")
        self.assertEqual(check_edge_report(self.dir).status, FAIL)

        path.write_text(json.dumps({"verdict": "EDGE_LIKELY"}))
        self.assertEqual(check_edge_report(self.dir).status, FAIL)           # no timestamp

        path.write_text(json.dumps({"verdict": "EDGE_LIKELY", "generated_utc": "2026-01-01T00:00:00"}))
        self.assertEqual(check_edge_report(self.dir).status, FAIL)           # naive timestamp

        future = datetime.now(timezone.utc).replace(year=datetime.now().year + 1).isoformat()
        path.write_text(json.dumps({"verdict": "EDGE_LIKELY", "generated_utc": future}))
        self.assertEqual(check_edge_report(self.dir).status, FAIL)           # from the future

    # ---------- order test ----------

    def test_order_test_round_trip_passes_and_leaves_the_account_flat(self):
        checks, _ = self.run_it(order_notional=20.0)

        for name in ("Order test: buy", "Order test: ledger matches broker",
                     "Order test: restart recovery", "Order test: sell"):
            self.assertEqual(checks[name].status, PASS, f"{name}: {checks[name].detail}")

        # cost diagnostics are deliberately warnings: they admit they are not exact fee measurements
        for name in ("Order test: execution price movement", "Order test: account equity diagnostic",
                     "Order test: fee verification"):
            self.assertEqual(checks[name].status, WARN)
            self.assertIn("not", checks[name].detail.lower())

        self.assertFalse([c for c in checks.values() if c.status == FAIL])
        self.assertEqual(self.sim.submit_count, 2)
        pos = self.sim.get_position()
        self.assertTrue(pos is None or pos.qty * pos.current_price < 1.0)

        runs = list((self.dir / "preflight_runs").iterdir())
        self.assertEqual(len(runs), 1)
        self.assertTrue((runs[0] / "trades.csv").exists())

    def test_each_order_test_gets_its_own_state_folder(self):
        self.run_it(order_notional=20.0)
        self.clock.advance(5)
        self.run_it(order_notional=20.0)

        self.assertEqual(len(list((self.dir / "preflight_runs").iterdir())), 2)

    def test_order_test_survives_crypto_fees_taken_from_the_btc_received(self):
        self.sim.asset_fee = 0.0025            # position ends up 0.25% smaller than the fill
        checks, _ = self.run_it(order_notional=20.0)

        for name in ("Order test: buy", "Order test: ledger matches broker", "Order test: sell"):
            self.assertEqual(checks[name].status, PASS, f"{name}: {checks[name].detail}")
        self.assertFalse([c for c in checks.values() if c.status == FAIL])

    def test_order_test_refuses_to_run_on_top_of_an_existing_position(self):
        self.sim.manual_buy(0.002)
        checks, _ = self.run_it(order_notional=20.0)

        self.assertEqual(checks["Account is flat"].status, WARN)
        self.assertEqual(checks["Order test"].status, FAIL)
        self.assertEqual(self.sim.submit_count, 0)

    def test_an_order_that_never_fills_is_reported_and_cleaned_up_not_ignored(self):
        self.sim.fill_mode = "hold"
        checks, _ = self.run_it(order_notional=20.0)

        self.assertEqual(checks["Order test: buy"].status, FAIL)
        self.assertIn("dashboard", checks["Order test: buy"].detail)
        self.assertIn("Order test: cleanup", checks)                        # cleanup was attempted
        self.assertEqual(self.sim.submit_count, 1, "no second order stacked on the stuck one")

    def test_a_rejected_entry_is_a_clean_failure_with_nothing_left_behind(self):
        self.sim.fail_next_submit = "reject"
        checks, _ = self.run_it(order_notional=20.0)

        self.assertEqual(checks["Order test: buy"].status, FAIL)
        self.assertIsNone(self.sim.get_position())

    # ---------- command line ----------

    def test_notional_is_validated_before_anything_touches_the_network(self):
        for bad in ("500", "-5", "0", "nan"):
            with self.subTest(notional=bad):
                with self.assertRaises(SystemExit) as ctx:
                    main(["--order-test", "--notional", bad])
                self.assertEqual(ctx.exception.code, 2)

        self.assertEqual(MAX_TEST_NOTIONAL, 50.0)


if __name__ == "__main__":
    unittest.main()
