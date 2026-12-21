"""
Run:  python -m unittest test_bot_v8 -v

Drives the real Bot.step() / run_cycle() against the simulated broker with a
synthetic price series that contains a strong, learnable pattern, so the model
produces real entry signals.
"""
import csv
import json
import logging
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import v8_validation as V
from bot_v8 import Bot, BotConfig, Paths, SingleInstance, replace_with_retry
from v8_execution import BrokerError
from v8_sim_broker import FakeClock, SimBroker

logging.disable(logging.CRITICAL)


def read_rows(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


class FakeData:
    def __init__(self, bars, cursor):
        self.bars, self.cursor = bars, cursor

    def latest_bar_time(self):
        return self.bars.index[self.cursor - 1]

    def history(self):
        return self.bars.iloc[: self.cursor].copy()

    def advance(self, n=1):
        self.cursor += n

    @property
    def price(self):
        return float(self.bars["close"].iloc[self.cursor - 1])


class Env:
    def __init__(self, tmp, **cfg):
        self.clock = FakeClock(1_699_920_000 + 600)   # 00:10 UTC
        self.broker = SimBroker(clock=self.clock)
        self.data = FakeData(V.synthetic_bars(n=4200, edge=True, seed=1), cursor=2400)
        self.broker.price = self.data.price
        self.paths = Paths(tmp)
        cfg.setdefault("max_daily_loss_usd", 1e9)
        cfg.setdefault("max_total_drawdown_usd", 1e9)
        self.cfg = BotConfig(**cfg)
        self.bot = Bot(self.broker, self.data, self.paths, self.cfg, self.clock)
        self.bot.startup()

    def restart(self):
        self.bot = Bot(self.broker, self.data, self.paths, self.cfg, self.clock)
        self.bot.startup()
        return self.bot

    def tick(self, n=1):
        for _ in range(n):
            self.data.advance(1)
            self.clock.advance(3600)
            self.broker.price = self.data.price
            self.broker.tick()
            self.bot.step()

    def write_report(self, verdict="EDGE_LIKELY", edge=0.0, age_days=0, config_hash=None, source="alpaca"):
        when = datetime.fromtimestamp(self.clock() - age_days * 86400, tz=timezone.utc).isoformat()
        self.paths.edge_report.write_text(json.dumps({
            "verdict": verdict, "buy_edge": edge, "generated_utc": when,
            "config_hash": config_hash or V.model_config_hash(), "source": source,
        }))

    def tick_until(self, predicate, limit=200):
        for _ in range(limit):
            if predicate():
                return True
            self.tick()
        return predicate()

    @property
    def in_position(self):
        return self.bot.mgr.ledger["qty"] * self.broker.price >= 1.0

    def trades(self):
        return read_rows(self.paths.trades)

    def entries(self):
        return [r for r in self.bot.mgr.orders.values() if r["kind"] == "entry" and r["filled_qty"] > 0]


class BotBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def env(self, **cfg):
        return Env(self.tmp.name, **cfg)


class TestEdgeGate(BotBase):
    def test_without_an_edge_report_it_never_trades_but_keeps_logging_predictions(self):
        e = self.env()
        e.tick(40)

        self.assertEqual(e.broker.submit_count, 0)
        rows = read_rows(e.paths.predictions)
        self.assertGreater(len(rows), 30, "forward evidence must accumulate even when not trading")
        self.assertFalse(e.bot.entry_decision()[0])

    def test_no_edge_verdict_blocks_trading(self):
        e = self.env()
        e.write_report("NO_EDGE", edge=None)
        e.tick(40)
        self.assertEqual(e.broker.submit_count, 0)

    def test_inconclusive_stale_mismatched_and_synthetic_reports_all_block(self):
        for kwargs in ({"verdict": "INCONCLUSIVE"}, {"age_days": 20}, {"config_hash": "deadbeef0000"}, {"source": "synthetic"}):
            with self.subTest(**kwargs):
                e = self.env()
                e.write_report(**kwargs)
                e.tick(30)
                self.assertEqual(e.broker.submit_count, 0)

    def test_validated_edge_enters_holds_three_hours_then_exits(self):
        e = self.env()
        e.write_report("EDGE_LIKELY", edge=0.0)

        self.assertTrue(e.tick_until(lambda: len(e.trades()) >= 1, limit=300), "never completed a trade")

        row = e.trades()[0]
        self.assertEqual(row["tag"], "validated")
        self.assertEqual(row["reason"], "time_exit")
        self.assertAlmostEqual(float(row["held_hours"]), V.PREDICTION_HORIZON, delta=0.1)
        self.assertFalse(e.in_position, "position is flat after the time exit")

    def test_explore_policy_trades_without_a_report_and_tags_them(self):
        e = self.env(entry_policy="paper_explore", explore_edge=0.0)
        self.assertTrue(e.tick_until(lambda: len(e.trades()) >= 1, limit=300))
        self.assertEqual(e.trades()[0]["tag"], "explore")


class TestKillSwitch(BotBase):
    def test_stop_cancels_entries_flattens_and_blocks_until_removed(self):
        e = self.env()
        e.write_report("EDGE_LIKELY", edge=0.0)
        self.assertTrue(e.tick_until(lambda: e.in_position))

        e.paths.kill.write_text("")
        e.tick()

        self.assertIn("kill_switch", e.bot.halts)
        self.assertFalse(e.in_position)
        pos = e.broker.get_position()
        self.assertTrue(pos is None or pos.qty * pos.current_price < 1.0)

        orders_during_halt = e.broker.submit_count
        e.tick(12)
        self.assertEqual(e.broker.submit_count, orders_during_halt, "no new entries while STOP exists")

        e.paths.kill.unlink()
        e.tick()
        self.assertNotIn("kill_switch", e.bot.halts)
        self.assertTrue(e.tick_until(lambda: e.broker.submit_count > orders_during_halt, limit=300),
                        "trading should resume after STOP is removed")

    def test_stop_with_a_pending_entry_cancels_it_and_never_exits_a_position_that_isnt_there(self):
        e = self.env()
        e.write_report("EDGE_LIKELY", edge=0.0)
        e.broker.fill_mode = "hold"

        self.assertTrue(e.tick_until(lambda: e.bot.mgr.has_unresolved()))
        self.assertEqual(e.broker.submit_count, 1)

        e.paths.kill.write_text("")
        e.tick(2)

        self.assertFalse(e.bot.mgr.has_unresolved(), "cancellation verified")
        order = list(e.broker.orders.values())[0]
        self.assertEqual(order.status, "canceled")
        self.assertEqual(e.broker.submit_count, 1, "no exit order was sent")
        self.assertIsNone(e.broker.get_position())

    def test_removing_stop_does_not_clear_a_drawdown_halt(self):
        e = self.env(max_total_drawdown_usd=50.0)
        e.write_report("EDGE_LIKELY", edge=0.0)
        e.tick(2)

        e.broker.cash -= 60                    # equity falls 60 from its high-water mark
        e.tick()
        self.assertIn("max_total_drawdown", e.bot.halts)

        e.paths.kill.write_text("")
        e.tick()
        self.assertIn("kill_switch", e.bot.halts)

        e.paths.kill.unlink()
        e.tick(3)
        self.assertNotIn("kill_switch", e.bot.halts)
        self.assertIn("max_total_drawdown", e.bot.halts, "only a deliberate reset may clear this")

        e.paths.reset.write_text("")
        e.tick()
        self.assertNotIn("max_total_drawdown", e.bot.halts)
        self.assertFalse(e.paths.reset.exists())

        e.tick(3)
        self.assertNotIn("max_total_drawdown", e.bot.halts, "high-water mark was reset, no instant re-halt")


class TestRisk(BotBase):
    def test_daily_loss_halts_then_clears_on_the_next_utc_day(self):
        e = self.env(max_daily_loss_usd=10.0)
        e.tick(1)
        e.broker.cash -= 12
        e.tick()
        self.assertIn("daily_loss", e.bot.halts)

        e.clock.advance(86400)
        e.tick()
        self.assertNotIn("daily_loss", e.bot.halts)

    def test_disaster_stop_exits_and_blocks_new_entries_for_hours(self):
        e = self.env(entry_policy="paper_explore", explore_edge=0.0)
        self.assertTrue(e.tick_until(lambda: e.in_position))

        e.broker.price *= 0.90                 # 10% crash on a $100 position
        e.bot.step()

        rows = e.trades()
        self.assertEqual(rows[-1]["reason"], "position_stop")
        self.assertGreater(e.bot.state["no_buy_until"], e.clock())

        entries_before = len(e.entries())
        e.tick(3)
        self.assertEqual(len(e.entries()), entries_before, "stop-out cooldown holds")


class TestRecovery(BotBase):
    def test_restart_with_a_pending_order_does_not_duplicate_it(self):
        e = self.env()
        e.write_report("EDGE_LIKELY", edge=0.0)
        e.broker.fill_mode = "hold"

        self.assertTrue(e.tick_until(lambda: e.bot.mgr.has_unresolved()))
        self.assertEqual(e.broker.submit_count, 1)

        e.restart()
        for _ in range(3):
            e.bot.step()                       # same moment in time: order is not stale
        self.assertEqual(e.broker.submit_count, 1, "restart must not resubmit")
        self.assertTrue(e.bot.mgr.has_unresolved())

        e.broker.release()
        e.bot.step()
        self.assertFalse(e.bot.mgr.has_unresolved())
        self.assertGreater(e.bot.mgr.ledger["qty"], 0)

    def test_a_stale_pending_order_is_cancelled_after_a_restart_not_duplicated(self):
        e = self.env()
        e.write_report("EDGE_LIKELY", edge=0.0)
        e.broker.fill_mode = "hold"

        self.assertTrue(e.tick_until(lambda: e.bot.mgr.has_unresolved()))
        e.restart()
        e.clock.advance(400)                   # now it IS stale
        e.bot.step()
        e.bot.step()

        order = list(e.broker.orders.values())[0]
        self.assertEqual(order.status, "canceled")
        self.assertEqual(e.broker.submit_count, 1)

    def test_repeated_errors_halt_then_clear_once_the_api_recovers(self):
        e = self.env()
        e.write_report("EDGE_LIKELY", edge=0.0)
        e.tick(2)

        real = e.broker.get_account

        def broken():
            raise BrokerError("network down")

        e.broker.get_account = broken
        for _ in range(e.cfg.error_halt_after):
            e.bot.run_cycle()
        self.assertIn("repeated_errors", e.bot.halts)

        e.broker.get_account = real
        e.bot.run_cycle()
        self.assertNotIn("repeated_errors", e.bot.halts)
        self.assertEqual(e.bot.consecutive_errors, 0)

    def test_manual_position_blocks_trading_until_adopted(self):
        e = self.env()
        e.write_report("EDGE_LIKELY", edge=0.0)
        e.tick(1)

        e.broker.manual_buy(0.002)
        e.tick(3)

        self.assertTrue(e.bot.mgr.flags["position_mismatch"])
        self.assertIn("blocked", e.bot.status)
        self.assertEqual(e.broker.submit_count, 0)

        e.paths.adopt.write_text("")
        e.tick()
        self.assertFalse(e.bot.mgr.flags["position_mismatch"])
        self.assertAlmostEqual(e.bot.mgr.ledger["qty"], 0.002, places=9)


class TestLogging(BotBase):
    def test_prediction_rows_are_scored_against_what_actually_happened(self):
        e = self.env()
        e.tick(12)

        rows = read_rows(e.paths.predictions)
        self.assertGreater(len(rows), 5)

        bars = e.data.bars
        for r in rows:
            t = V.pd.Timestamp(r["bar_time"])
            actual = bars["close"].loc[t + V.pd.Timedelta(hours=3)] / bars["close"].loc[t] - 1
            self.assertAlmostEqual(float(r["future_return"]), actual, places=5)
            self.assertEqual(int(r["exceeded_cost"]), int(actual > V.ROUND_TRIP_COST))

    def test_status_file_is_written_each_cycle(self):
        e = self.env()
        e.bot.run_cycle()
        status = json.loads(e.paths.status.read_text())

        for key in ("updated_utc", "halts", "entry_policy", "edge_gate_note", "unresolved_orders"):
            self.assertIn(key, status)


class TestReport(BotBase):
    def test_daily_report_builds_from_real_bot_output(self):
        import report_v8

        e = self.env(entry_policy="paper_explore", explore_edge=0.0)
        e.tick(90)
        e.bot.run_cycle()

        text = report_v8.build_report(self.tmp.name)

        for heading in ("HEALTH", "HISTORICAL EDGE REPORT", "PAPER TRADES", "FORWARD TEST", "BOT vs JUST HOLDING BTC"):
            self.assertIn(heading, text)
        self.assertIn("explore", text)                 # trades are labelled as unvalidated
        self.assertIn("Brier skill", text)

    def test_daily_report_file_is_written_when_the_utc_day_changes(self):
        e = self.env()
        e.tick(30)                                     # crosses UTC midnight
        files = list(e.paths.reports.glob("*.txt"))
        self.assertGreaterEqual(len(files), 1)


class TestSupervision(BotBase):
    def test_a_sleeping_pc_is_noticed_and_reported(self):
        e = self.env()
        e.bot.run_cycle()
        e.clock.advance(3 * 3600)                  # the PC slept for three hours
        e.bot.run_cycle()

        self.assertAlmostEqual(e.bot.status["loop_gap_minutes"], 180, delta=1)
        status = json.loads(e.paths.status.read_text())
        self.assertIn("loop_gap_minutes", status)

        e.clock.advance(300)
        e.bot.run_cycle()
        self.assertNotIn("loop_gap_minutes", e.bot.status, "normal cycles do not warn")

    def test_backoff_after_errors_is_not_mistaken_for_a_gap(self):
        e = self.env()
        real = e.broker.get_account

        def broken():
            raise BrokerError("down")

        e.broker.get_account = broken
        for _ in range(4):
            delay = e.bot.run_cycle()
            e.clock.advance(delay)

        e.broker.get_account = real
        e.bot.run_cycle()
        self.assertNotIn("loop_gap_minutes", e.bot.status)


class TestWindowsSafety(BotBase):
    def test_a_refused_replace_is_retried_then_succeeds(self):
        class Flaky:
            calls = 0

            def replace(self, dest):
                Flaky.calls += 1
                if Flaky.calls < 3:
                    raise PermissionError("file in use")

        replace_with_retry(Flaky(), "dest", sleep=lambda s: None)
        self.assertEqual(Flaky.calls, 3)

    def test_a_replace_that_never_works_eventually_raises_instead_of_hanging(self):
        class Stuck:
            calls = 0

            def replace(self, dest):
                Stuck.calls += 1
                raise PermissionError("file in use")

        with self.assertRaises(PermissionError):
            replace_with_retry(Stuck(), "dest", attempts=4, sleep=lambda s: None)
        self.assertEqual(Stuck.calls, 4)

    def test_the_state_file_survives_being_briefly_locked(self):
        from unittest import mock

        e = self.env()
        real = Path.replace
        calls = {"n": 0}

        def flaky(self, target):
            calls["n"] += 1
            if calls["n"] <= 2:
                raise PermissionError("antivirus has it open")
            return real(self, target)

        with mock.patch.object(Path, "replace", flaky), mock.patch("bot_v8.time.sleep", lambda s: None):
            e.bot.save()

        self.assertGreaterEqual(calls["n"], 3)
        json.loads(e.paths.state.read_text(encoding="utf-8"))          # intact and valid

    def test_predictions_are_kept_and_written_later_if_the_csv_is_locked(self):
        from unittest import mock

        e = self.env()
        with mock.patch("bot_v8._append_row", side_effect=PermissionError("open in Excel")):
            e.tick(10)                                                   # must not raise or drop anything
        self.assertEqual(len(read_rows(e.paths.predictions)), 0)
        self.assertGreater(len(e.bot.state["pending_predictions"]), 3, "unwritten rows are retained")

        e.tick(2)                                                        # Excel closed
        self.assertGreater(len(read_rows(e.paths.predictions)), 5, "backlog was written")

    def test_a_second_bot_in_the_same_folder_is_refused(self):
        a, b = SingleInstance(self.tmp.name), SingleInstance(self.tmp.name)

        self.assertTrue(a.acquire())
        self.assertFalse(b.acquire())
        a.release()
        self.assertTrue(b.acquire(), "the slot is free again once the first bot exits")
        b.release()

    def test_bots_in_different_folders_do_not_block_each_other(self):
        with tempfile.TemporaryDirectory() as other:
            a, b = SingleInstance(self.tmp.name), SingleInstance(other)
            self.assertTrue(a.acquire())
            self.assertTrue(b.acquire())
            a.release()
            b.release()


class TestShutdown(unittest.TestCase):
    def test_sigterm_from_systemd_becomes_a_clean_keyboard_interrupt(self):
        import signal
        from bot_v8 import install_signal_handlers

        old = signal.getsignal(signal.SIGTERM)
        try:
            install_signal_handlers()
            with self.assertRaises(KeyboardInterrupt):
                signal.raise_signal(signal.SIGTERM)
        finally:
            signal.signal(signal.SIGTERM, old)


class TestServiceBehaviour(BotBase):
    def test_startup_survives_the_network_being_down(self):
        e = self.env()

        def down(*a, **k):
            raise BrokerError("network is down")

        e.broker.get_open_orders = down
        e.bot.startup()                                  # must not raise

    @unittest.skipIf(__import__("os").name == "nt", "SIGTERM delivery works differently on Windows")
    def test_a_real_process_exits_cleanly_and_quickly_on_sigterm(self):
        """Runs the real main() in a child process, sends SIGTERM like `systemctl stop`, checks the exit."""
        import subprocess
        import sys
        import time

        driver = (
            "import os, signal, sys, threading\n"
            "sys.path.insert(0, %r)\n"
            "import alpaca.trading.client as c\n"
            "import v8_data, bot_v8\n"
            "from v8_sim_broker import SimBroker\n"
            "class T:\n"
            "    def __init__(self, *a, **k): pass\n"
            "c.TradingClient = T\n"
            "bot_v8.AlpacaBroker = lambda t: SimBroker()\n"
            "class D:\n"
            "    def latest_bar_time(self): return None\n"
            "v8_data.AlpacaData = lambda days=730: D()\n"
            "os.environ['ALPACA_KEY'] = 'k'; os.environ['ALPACA_SECRET'] = 's'\n"
            "threading.Timer(2.0, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()\n"
            "sys.exit(bot_v8.main(['--dir', %r]) or 0)\n"
        ) % (str(Path(__file__).resolve().parent), self.tmp.name)

        start = time.time()
        proc = subprocess.run([sys.executable, "-c", driver], capture_output=True, text=True, timeout=60)
        elapsed = time.time() - start

        self.assertEqual(proc.returncode, 0, proc.stderr[-800:])
        self.assertLess(elapsed, 15, "must not wait out the 5-minute loop sleep")
        self.assertIn("Stopped", proc.stdout)
        log_text = (Path(self.tmp.name) / "bot.log").read_text(encoding="utf-8")
        self.assertIn("Bot stopped manually", log_text)

        # the single-instance slot was released with the process
        guard = SingleInstance(self.tmp.name)
        self.assertTrue(guard.acquire())
        guard.release()


if __name__ == "__main__":
    unittest.main()
