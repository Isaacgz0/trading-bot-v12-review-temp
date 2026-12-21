"""
Run:  python -m unittest test_v8 -v

Execution tests use a simulated broker that produces partial fills, rejections,
lost submissions, lookup errors and manual trades. Validation tests use synthetic
data where the right answer is known (no edge vs. a planted edge).
"""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import v8_validation as V
from v8_execution import ExecConfig, ExecutionManager
from v8_sim_broker import FakeClock, SimBroker


def read_rows(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


class ExecBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.clock = FakeClock()
        self.broker = SimBroker(clock=self.clock)
        self.state_path = self.dir / "state.json"
        self.fills = self.dir / "fills.csv"
        self.trades = self.dir / "trades.csv"
        self.mgr = self.new_manager({})

    def tearDown(self):
        self.tmp.cleanup()

    def new_manager(self, state):
        def save():
            self.state_path.write_text(json.dumps(state))

        return ExecutionManager(
            self.broker, state, save, ExecConfig(), self.clock,
            fills_file=str(self.fills), trades_file=str(self.trades),
        )

    def restart(self):
        """Simulates killing and restarting the bot: everything comes back from disk only."""
        state = json.loads(self.state_path.read_text())
        self.mgr = self.new_manager(state)
        return self.mgr

    def enter(self, notional=1000.0):
        cid = self.mgr.submit_entry(notional)
        self.mgr.reconcile()
        return cid


class TestFills(ExecBase):
    def test_ledger_uses_actual_fill_price_not_quote(self):
        self.broker.slippage = 0.001            # fills 0.1% worse than the quote
        self.enter(1000.0)

        L = self.mgr.ledger
        self.assertAlmostEqual(L["avg_cost"], 50050.0, places=4)
        self.assertNotAlmostEqual(L["avg_cost"], self.broker.price, places=0)
        self.assertAlmostEqual(L["qty"] * L["avg_cost"], 1000.0, places=4)

    def test_partial_entry_is_tracked_then_stale_cancel_is_verified(self):
        self.broker.fill_mode = "partial"
        self.broker.cancel_delay = True
        cid = self.enter(1000.0)
        rec = self.mgr.orders[cid]

        self.assertEqual(rec["status"], "partially_filled")
        self.assertAlmostEqual(rec["remaining_notional"], 600.0, places=2)
        self.assertAlmostEqual(self.mgr.ledger["qty"] * 50000, 400.0, places=2)

        # Order goes stale: the manager requests cancellation but must NOT assume it worked.
        self.clock.advance(400)
        self.mgr.reconcile()
        self.assertIsNotNone(rec["cancel_requested_at"])
        self.assertFalse(rec["resolved"], "cancel is requested, not yet verified")
        self.assertFalse(self.mgr.entries_allowed())

        # Broker completes the cancel. Only now is it resolved.
        self.broker.tick()
        self.mgr.reconcile()
        self.assertTrue(rec["resolved"])
        self.assertEqual(rec["final_status"], "canceled")
        self.assertAlmostEqual(self.mgr.ledger["qty"] * 50000, 400.0, places=2)   # only what really filled
        self.assertTrue(self.mgr.entries_allowed())

    def test_partial_exit_does_not_pretend_position_is_closed(self):
        self.enter(1000.0)
        total = self.mgr.ledger["qty"]

        self.broker.fill_mode = "partial"
        self.mgr.submit_exit(total, "test")
        self.mgr.reconcile()

        self.assertGreater(self.mgr.ledger["qty"], 0)
        self.assertAlmostEqual(self.mgr.ledger["qty"], total * 0.6, places=9)
        self.assertIsNotNone(self.mgr.position_view())
        self.assertTrue(self.mgr.has_unresolved())

        rec = [r for r in self.mgr.orders.values() if r["kind"] == "exit"][0]
        self.assertAlmostEqual(rec["filled_qty"], total * 0.4, places=9)
        self.assertAlmostEqual(rec["remaining_qty"], total * 0.6, places=9)

        self.broker.tick()
        self.mgr.reconcile()
        self.broker.tick()
        self.mgr.reconcile()

        self.assertAlmostEqual(self.mgr.ledger["qty"], 0.0, places=9)
        self.assertIsNone(self.mgr.position_view())
        self.assertFalse(self.mgr.has_unresolved())

        rows = read_rows(self.trades)
        self.assertEqual(len(rows), 3, "one journal row per partial fill")
        self.assertAlmostEqual(sum(float(r["qty"]) for r in rows), total, places=8)

    def test_cancelled_partial_exit_leaves_remainder_that_can_be_flattened(self):
        self.enter(1000.0)
        total = self.mgr.ledger["qty"]

        self.broker.fill_mode = "partial"
        self.mgr.submit_exit(total, "test")
        oid = [r for r in self.mgr.orders.values() if r["kind"] == "exit"][0]["broker_order_id"]
        self.broker.cancel_order(oid)
        self.mgr.reconcile()

        self.assertFalse(self.mgr.has_unresolved())
        self.assertAlmostEqual(self.mgr.ledger["qty"], total * 0.6, places=9)

        self.broker.fill_mode = "instant"
        self.assertEqual(self.mgr.flatten_if_safe("test"), "exit_submitted")
        self.mgr.reconcile()
        self.assertIsNone(self.mgr.position_view())
        self.assertEqual(self.mgr.flatten_if_safe("test"), "flat")

    def test_rejection_changes_nothing(self):
        self.broker.fail_next_submit = "reject"
        cid = self.mgr.submit_entry(1000.0)

        self.assertEqual(self.mgr.orders[cid]["final_status"], "rejected")
        self.assertEqual(self.mgr.ledger["qty"], 0.0)
        self.assertFalse(self.mgr.has_unresolved())

    def test_entries_and_exits_get_unique_client_order_ids(self):
        self.enter(1000.0)
        self.mgr.submit_exit(self.mgr.ledger["qty"], "x")
        self.mgr.reconcile()

        cids = list(self.mgr.orders)
        self.assertEqual(len(cids), len(set(cids)))
        self.assertTrue(any(c.startswith("v85-entry-") for c in cids))
        self.assertTrue(any(c.startswith("v85-exit-") for c in cids))


class TestUncertainOrders(ExecBase):
    def test_lost_response_then_restart_finds_order_without_duplicating_it(self):
        self.broker.fail_next_submit = "lost_after"      # broker got it, we saw a timeout
        cid = self.mgr.submit_entry(1000.0)

        self.assertTrue(self.mgr.orders[cid]["uncertain"])
        self.assertEqual(self.broker.submit_count, 1)

        mgr = self.restart()                              # crash + restart
        mgr.reconcile()

        self.assertTrue(mgr.orders[cid]["resolved"])
        self.assertEqual(mgr.orders[cid]["final_status"], "filled")
        self.assertAlmostEqual(mgr.ledger["qty"] * 50000, 1000.0, places=2)
        self.assertEqual(self.broker.submit_count, 1, "no second order was sent")

    def test_unknown_order_is_not_cleared_by_a_timer(self):
        self.broker.fail_next_submit = "lost_before"     # broker never saw it
        cid = self.mgr.submit_entry(1000.0)
        rec = self.mgr.orders[cid]

        self.clock.advance(3600)                          # an hour passes
        self.mgr.reconcile()
        self.assertFalse(rec["resolved"], "one not-found answer is not enough")

        self.clock.advance(3600 * 5)                      # five more hours, still just 2 answers
        self.mgr.reconcile()
        self.assertFalse(rec["resolved"], "elapsed time alone must never clear an order")
        self.assertFalse(self.mgr.entries_allowed())

        self.clock.advance(10)
        self.mgr.reconcile()
        self.assertTrue(rec["resolved"], "third definite not-found, spread over hours")
        self.assertEqual(rec["final_status"], "never_arrived")
        self.assertTrue(self.mgr.entries_allowed())

    def test_three_instant_not_found_answers_are_not_enough(self):
        self.broker.fail_next_submit = "lost_before"
        cid = self.mgr.submit_entry(1000.0)
        rec = self.mgr.orders[cid]

        self.clock.advance(130)                    # old enough since submission...
        for _ in range(3):                         # ...but 3 answers within seconds
            self.mgr.reconcile()
            self.clock.advance(5)
        self.assertFalse(rec["resolved"], "answers must be spread over time")

        self.clock.advance(130)
        self.mgr.reconcile()
        self.assertTrue(rec["resolved"])

    def test_lookup_errors_keep_everything_blocked(self):
        self.broker.fail_next_submit = "lost_after"
        cid = self.mgr.submit_entry(1000.0)

        self.broker.lookup_fail = True
        for _ in range(10):
            self.clock.advance(3600)
            self.mgr.reconcile()

        self.assertFalse(self.mgr.orders[cid]["resolved"])
        self.assertTrue(self.mgr.flags["uncertain_orders"])
        self.assertFalse(self.mgr.entries_allowed())

        self.broker.lookup_fail = False
        self.mgr.reconcile()
        self.assertTrue(self.mgr.orders[cid]["resolved"])
        self.assertAlmostEqual(self.mgr.ledger["qty"] * 50000, 1000.0, places=2)

    def test_order_written_off_but_arrives_late_is_reopened(self):
        self.broker.fail_next_submit = "lost_before"
        cid = self.mgr.submit_entry(1000.0)

        for _ in range(3):
            self.clock.advance(130)
            self.mgr.reconcile()
        self.assertEqual(self.mgr.orders[cid]["final_status"], "never_arrived")

        # The "lost" request finally reaches the broker.
        self.broker.fill_mode = "hold"
        self.broker._submit("buy", None, 1000.0, cid)
        self.mgr.reconcile()

        self.assertFalse(self.mgr.orders[cid]["resolved"], "re-opened, not ignored")

        self.broker.release()
        self.mgr.reconcile()
        self.assertTrue(self.mgr.orders[cid]["resolved"])
        self.assertAlmostEqual(self.mgr.ledger["qty"] * 50000, 1000.0, places=2)


class TestRestartSafety(ExecBase):
    def test_reconcile_and_restart_are_idempotent(self):
        self.enter(1000.0)
        qty = self.mgr.ledger["qty"]

        for _ in range(3):
            self.mgr.reconcile()
            self.restart().reconcile()

        self.assertAlmostEqual(self.mgr.ledger["qty"], qty, places=12)
        self.assertEqual(len(read_rows(self.fills)), 1)

    def test_journal_rows_survive_a_crash_before_flush(self):
        self.mgr.submit_entry(1000.0)          # fill applied + state saved, CSV not yet written
        self.assertEqual(len(read_rows(self.fills)), 0)

        mgr = self.restart()
        mgr.reconcile()                         # outbox flushed on startup
        self.assertEqual(len(read_rows(self.fills)), 1)

        self.restart().reconcile()
        self.assertEqual(len(read_rows(self.fills)), 1, "no duplicate after another restart")

    def test_pending_order_survives_restart(self):
        self.broker.fill_mode = "hold"
        cid = self.mgr.submit_entry(1000.0)

        mgr = self.restart()
        mgr.reconcile()
        self.assertFalse(mgr.orders[cid]["resolved"])
        self.assertFalse(mgr.entries_allowed())

        self.broker.release()
        mgr.reconcile()
        self.assertTrue(mgr.orders[cid]["resolved"])
        self.assertEqual(self.broker.submit_count, 1)


class TestPositionSafety(ExecBase):
    def test_manual_position_is_detected_and_blocks_trading(self):
        self.broker.manual_buy(0.5)
        self.clock.advance(120)

        self.mgr.reconcile()
        self.assertFalse(self.mgr.flags["position_mismatch"], "needs two confirmations")
        self.mgr.reconcile()

        self.assertTrue(self.mgr.flags["position_mismatch"])
        self.assertFalse(self.mgr.entries_allowed())

        self.mgr.adopt_broker_position()
        self.assertAlmostEqual(self.mgr.ledger["qty"], 0.5, places=9)
        self.assertFalse(self.mgr.flags["position_mismatch"])

    def test_manual_sale_of_our_position_is_detected(self):
        self.enter(1000.0)
        self.clock.advance(120)
        self.broker.manual_sell_all()

        self.mgr.reconcile()
        self.mgr.reconcile()
        self.assertTrue(self.mgr.flags["position_mismatch"])

    def test_untracked_open_order_is_detected_and_cancelled_by_kill_flow(self):
        self.broker.fill_mode = "hold"
        self.broker._submit("buy", None, 1000.0, "someone-elses-order")
        self.mgr.reconcile()

        self.assertEqual(len(self.mgr.flags["untracked_orders"]), 1)
        self.assertFalse(self.mgr.entries_allowed())

        self.mgr.cancel_open_entries()
        self.mgr.reconcile()
        self.assertEqual(self.mgr.flags["untracked_orders"], [])


class TestFlatten(ExecBase):
    def test_flatten_waits_for_verified_entry_cancellation_then_exits(self):
        self.broker.fill_mode = "partial"
        self.broker.cancel_delay = True
        cid = self.enter(1000.0)                    # 40% filled, still open

        self.assertEqual(self.mgr.flatten_if_safe("kill_switch"), "waiting_for_orders")
        self.assertIsNotNone(self.mgr.orders[cid]["cancel_requested_at"])
        self.assertEqual(self.broker.submit_count, 1, "no exit while the entry is still alive")

        self.broker.tick()                          # cancel completes
        self.broker.fill_mode = "instant"
        self.mgr.reconcile()
        self.assertTrue(self.mgr.orders[cid]["resolved"])

        self.assertEqual(self.mgr.flatten_if_safe("kill_switch"), "exit_submitted")
        self.mgr.reconcile()
        self.assertEqual(self.mgr.flatten_if_safe("kill_switch"), "flat")
        self.assertIsNone(self.broker.get_position())

    def test_flatten_never_stacks_exit_orders(self):
        self.enter(1000.0)
        self.broker.fill_mode = "hold"

        self.assertEqual(self.mgr.flatten_if_safe("x"), "exit_submitted")
        for _ in range(5):
            self.assertEqual(self.mgr.flatten_if_safe("x"), "waiting_for_orders")

        exits = [r for r in self.mgr.orders.values() if r["kind"] == "exit"]
        self.assertEqual(len(exits), 1)


class TestFillBookkeeping(ExecBase):
    def test_terminal_order_with_unpriced_fill_is_not_written_off(self):
        from v8_execution import OrderInfo

        rec = self.mgr._new_record("entry", "buy", "t", None)
        rec["requested_notional"] = 1000.0
        bad = OrderInfo(id="x1", client_order_id=rec["client_order_id"], side="buy",
                        status="filled", filled_qty=0.02, filled_avg_price=None)
        self.mgr._absorb(rec, bad)

        self.assertFalse(rec["resolved"], "a fill nobody recorded must not be forgotten")
        self.assertTrue(rec["uncertain"])
        self.assertFalse(self.mgr.entries_allowed())

        good = OrderInfo(id="x1", client_order_id=rec["client_order_id"], side="buy",
                         status="filled", filled_qty=0.02, filled_avg_price=50000.0)
        self.mgr._absorb(rec, good)

        self.assertTrue(rec["resolved"])
        self.assertAlmostEqual(self.mgr.ledger["qty"], 0.02, places=9)

    def test_flatten_reports_blocked_mismatch_instead_of_waiting_forever(self):
        self.broker.manual_buy(0.5)
        self.clock.advance(120)
        self.mgr.reconcile()
        self.mgr.reconcile()

        self.assertEqual(self.mgr.flatten_if_safe("kill_switch"), "blocked_position_mismatch")
        self.assertAlmostEqual(self.broker.pos_qty, 0.5)       # not ours: untouched

        self.mgr.adopt_broker_position()                        # operator decision
        self.assertEqual(self.mgr.flatten_if_safe("kill_switch"), "exit_submitted")


class TestFeesTakenInTheAsset(ExecBase):
    """Alpaca may withhold crypto fees from the BTC you receive. The ledger must survive that."""

    def test_the_simulated_broker_really_rejects_overselling(self):
        from v8_execution import OrderRejected

        self.broker.asset_fee = 0.0025
        self.enter(1000.0)
        gross = self.mgr.ledger["qty"]

        self.assertGreater(gross, self.broker.pos_qty)
        with self.assertRaises(OrderRejected):
            self.broker.submit_market_sell(gross, "manual-test")

    def test_exit_never_asks_for_more_than_the_broker_holds(self):
        self.broker.asset_fee = 0.0025
        self.enter(1000.0)
        gross = self.mgr.ledger["qty"]

        cid = self.mgr.submit_exit(gross, "t")
        self.mgr.reconcile()

        self.assertEqual(self.mgr.orders[cid]["final_status"], "filled", "not rejected for insufficient balance")
        self.assertIsNone(self.mgr.position_view())
        self.assertLess(self.broker.pos_qty * 50000, 1.0)

    def test_ledger_follows_the_broker_after_a_fee_sized_gap(self):
        self.broker.asset_fee = 0.0025
        self.enter(1000.0)
        self.assertGreater(self.mgr.ledger["qty"], self.broker.pos_qty)

        self.clock.advance(120)
        self.mgr.reconcile()

        self.assertAlmostEqual(self.mgr.ledger["qty"], self.broker.pos_qty, places=12)
        self.assertFalse(self.mgr.flags["position_mismatch"])

    def test_a_large_gap_is_still_a_mismatch_not_a_fee(self):
        self.broker.asset_fee = 0.05            # 5% missing is not a fee
        self.enter(1000.0)
        original = self.mgr.ledger["qty"]

        self.clock.advance(120)
        self.mgr.reconcile()
        self.mgr.reconcile()

        self.assertAlmostEqual(self.mgr.ledger["qty"], original, places=12, msg="ledger must not be rewritten")
        self.assertTrue(self.mgr.flags["position_mismatch"])


class TestLockedFiles(ExecBase):
    """Windows locks a CSV that is open in Excel. That must never crash the bot or lose a row."""

    def test_a_locked_journal_keeps_the_rows_and_writes_them_later(self):
        from unittest import mock

        with mock.patch("v8_execution._append_row", side_effect=PermissionError("locked by Excel")):
            self.enter(1000.0)                        # must not raise
            self.mgr.reconcile()
            self.assertTrue(self.mgr.state["outbox"], "rows stay queued while the file is locked")
            self.assertEqual(len(read_rows(self.fills)), 0)

        self.mgr.reconcile()                          # Excel closed
        self.assertEqual(self.mgr.state["outbox"], [])
        self.assertEqual(len(read_rows(self.fills)), 1)

        self.restart().reconcile()
        self.assertEqual(len(read_rows(self.fills)), 1, "no duplicate after a restart")

    def test_trading_logic_keeps_working_while_the_journal_is_locked(self):
        from unittest import mock

        with mock.patch("v8_execution._append_row", side_effect=PermissionError("locked")):
            self.enter(1000.0)
            self.mgr.submit_exit(self.mgr.ledger["qty"], "t")
            self.mgr.reconcile()

            self.assertFalse(self.mgr.has_unresolved())
            self.assertIsNone(self.mgr.position_view())

        self.mgr.reconcile()
        self.assertEqual(len(read_rows(self.trades)), 1)


class TestValidation(unittest.TestCase):
    def test_walk_forward_never_trains_on_or_near_its_test_data(self):
        ds = V.make_dataset(V.synthetic_bars(n=6000, edge=False, seed=5))
        oos = V.walk_forward(ds)

        self.assertGreater(oos["fold"].nunique(), 5)

        gap_hours = (oos.index.to_series() - oos["train_end"]).dt.total_seconds() / 3600
        self.assertGreaterEqual(gap_hours.min(), V.EMBARGO + 1)

        # test periods only move forward in time
        self.assertTrue(oos.index.is_monotonic_increasing)

        # each fold's training data ends before the previous fold's test data ends,
        # i.e. models are retrained on an EXPANDING window
        ends = oos.groupby("fold")["train_end"].first()
        self.assertTrue(ends.is_monotonic_increasing)

    def test_random_walks_are_never_called_an_edge(self):
        for seed in (1, 2, 3, 4):
            rep = V.run_research(V.synthetic_bars(n=12000, edge=False, seed=seed))
            self.assertNotEqual(rep["verdict"], "EDGE_LIKELY", f"false positive on seed {seed}")

    def test_a_real_planted_edge_is_found(self):
        rep = V.run_research(V.synthetic_bars(n=12000, edge=True, seed=1))
        self.assertEqual(rep["verdict"], "EDGE_LIKELY", rep.get("reasons"))
        self.assertIsNotNone(rep["buy_edge"])

    def test_periods_are_strictly_ordered_and_separate(self):
        rep = V.run_research(V.synthetic_bars(n=12000, edge=True, seed=1))
        self.assertLess(rep["development"]["end"], rep["selection"]["start"])
        self.assertLess(rep["selection"]["end"], rep["final_test"]["start"])

    def test_metrics_match_hand_calculation(self):
        t = pd.DataFrame({
            "exit_time": pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC"),
            "net_return": [0.01, -0.005, 0.02, -0.01],
        })
        m = V.trade_metrics(t)

        self.assertEqual(m["n_trades"], 4)
        self.assertAlmostEqual(m["expectancy"], 0.00375, places=8)
        self.assertAlmostEqual(m["profit_factor"], 2.0, places=8)
        self.assertAlmostEqual(m["max_drawdown_usd"], 1.0, places=8)   # 2.5 peak -> 1.5 trough, on $100
        self.assertAlmostEqual(m["win_rate"], 0.5)

    def test_calibration_returns_five_buckets(self):
        rep = V.run_research(V.synthetic_bars(n=12000, edge=True, seed=1))
        cal = rep["final_test"]["predictions"]["calibration"]
        self.assertEqual(len(cal), 5)
        self.assertIsNotNone(rep["final_test"]["predictions"]["calibration_error"])

    def test_bootstrap_interval_excludes_zero_for_a_real_effect_and_includes_it_for_noise(self):
        import numpy as np

        rng = np.random.default_rng(0)
        lo, hi, p = V.bootstrap_mean_ci(rng.normal(0.01, 0.01, 40))
        self.assertGreater(lo, 0)
        self.assertLess(p, 0.01)

        lo, hi, p = V.bootstrap_mean_ci(rng.normal(0.0, 0.02, 40))
        self.assertLessEqual(lo, 0)

        self.assertEqual(V.bootstrap_mean_ci([0.01, 0.02]), (None, None, None))

    def test_an_interval_that_includes_zero_blocks_the_edge_verdict(self):
        bars = V.synthetic_bars(n=12000, edge=True, seed=1)
        self.assertEqual(V.run_research(bars)["verdict"], "EDGE_LIKELY")

        original = V.bootstrap_mean_ci
        try:
            V.bootstrap_mean_ci = lambda *a, **k: (-0.001, 0.02, 0.2)      # pretend luck cannot be ruled out
            rep = V.run_research(bars)
        finally:
            V.bootstrap_mean_ci = original

        self.assertEqual(rep["verdict"], "INCONCLUSIVE")
        self.assertIn("bootstrap", " ".join(rep["reasons"]))

    def test_expected_trade_frequency_is_reported(self):
        rep = V.run_research(V.synthetic_bars(n=12000, edge=True, seed=1))
        per_week = rep["final_test"]["trades_at_chosen_edge"]["trades_per_week"]
        self.assertGreater(per_week, 0.5)
        self.assertLess(per_week, 20)

    def test_config_hash_changes_when_the_model_changes(self):
        before = V.model_config_hash()
        old = V.FAST
        try:
            V.FAST = old + 1
            self.assertNotEqual(before, V.model_config_hash())
        finally:
            V.FAST = old
        self.assertEqual(before, V.model_config_hash())


if __name__ == "__main__":
    unittest.main()
