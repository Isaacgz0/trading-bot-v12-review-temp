"""
Run:  python -m unittest test_alpaca_adapter -v

These tests cannot reach Alpaca. They do the next best thing: they feed the REAL adapter
(AlpacaBroker, AlpacaData) the REAL alpaca-py model classes and error types, shaped the way
the API returns them (string quantities, "BTC/USD" on orders but "BTCUSD" on positions,
HTTP status codes inside APIError). If the SDK or my assumptions about it are wrong,
this is where it shows up, instead of on your account.
"""
import json
import tempfile
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from alpaca.common.exceptions import APIError
from alpaca.trading.enums import (
    AccountStatus, AssetClass, AssetExchange, OrderClass, OrderSide, OrderStatus,
    PositionSide, TimeInForce,
)
from alpaca.trading.models import Order, Position, TradeAccount

from v8_data import AlpacaData, regularize_hourly
from v8_execution import AlpacaBroker, BrokerError, ExecConfig, ExecutionManager, OrderRejected
from v8_sim_broker import FakeClock, SimBroker

NOW = datetime(2026, 1, 5, 12, 0, tzinfo=timezone.utc)


# ---------- builders for genuine SDK objects ----------

def make_order(symbol="BTC/USD", side=OrderSide.BUY, status=OrderStatus.NEW, cid="c1",
               qty=None, notional=None, filled_qty="0", filled_avg_price=None, filled_at=None, oid=None):
    return Order(
        id=oid or uuid.uuid4(), client_order_id=cid,
        created_at=NOW, updated_at=NOW, submitted_at=NOW,
        order_class=OrderClass.SIMPLE, time_in_force=TimeInForce.GTC,
        status=status, extended_hours=False,
        symbol=symbol, side=side, qty=qty, notional=notional,
        filled_qty=filled_qty, filled_avg_price=filled_avg_price, filled_at=filled_at,
    )


def make_position(symbol="BTCUSD", qty="0.002", avg="50000", price="51000", pl="2.0"):
    return Position(
        asset_id=uuid.uuid4(), symbol=symbol, exchange=AssetExchange.CRYPTO,
        asset_class=AssetClass.CRYPTO, avg_entry_price=avg, qty=qty,
        side=PositionSide.LONG, cost_basis="100", current_price=price, unrealized_pl=pl,
    )


def make_account(status=AccountStatus.ACTIVE, equity="100000.5", cash="99000.25"):
    return TradeAccount(id=uuid.uuid4(), account_number="PA123", status=status, equity=equity, cash=cash)


class FakeHTTPError:
    def __init__(self, code):
        self.response = type("R", (), {"status_code": code})()
        self.request = None


def api_error(code, msg="boom"):
    return APIError(json.dumps({"code": code * 10000, "message": msg}), FakeHTTPError(code))


# ---------- a scripted trading client ----------

class ScriptedClient:
    """Returns real SDK objects, or raises whatever the test queues up."""

    def __init__(self):
        self.account = make_account()
        self.positions = []
        self.orders = []                 # open orders returned by get_orders
        self.by_id = {}
        self.by_cid = {}
        self.raise_on = {}               # method name -> exception to raise
        self.submitted = []
        self.cancelled = []
        self.last_orders_filter = None
        self.submit_result = None

    def _maybe_raise(self, name):
        if name in self.raise_on:
            raise self.raise_on[name]

    def get_account(self):
        self._maybe_raise("get_account")
        return self.account

    def get_all_positions(self):
        self._maybe_raise("get_all_positions")
        return self.positions

    def get_orders(self, filter=None):
        self._maybe_raise("get_orders")
        self.last_orders_filter = filter
        return self.orders

    def get_order_by_id(self, order_id):
        self._maybe_raise("get_order_by_id")
        if str(order_id) not in self.by_id:
            raise api_error(404, "order not found")
        return self.by_id[str(order_id)]

    def get_order_by_client_id(self, client_id):
        self._maybe_raise("get_order_by_client_id")
        if client_id not in self.by_cid:
            raise api_error(404, "order not found")
        return self.by_cid[client_id]

    def submit_order(self, order_data):
        self._maybe_raise("submit_order")
        self.submitted.append(order_data)
        return self.submit_result

    def cancel_order_by_id(self, order_id):
        self._maybe_raise("cancel_order_by_id")
        self.cancelled.append(str(order_id))


# ============================================================

class TestAccountAndPositions(unittest.TestCase):
    def setUp(self):
        self.client = ScriptedClient()
        self.broker = AlpacaBroker(self.client)

    def test_account_fields_and_active_flag(self):
        a = self.broker.get_account()
        self.assertEqual((a.equity, a.cash, a.active), (100000.5, 99000.25, True))

        self.client.account = make_account(status=AccountStatus.ACCOUNT_UPDATED)
        self.assertFalse(self.broker.get_account().active)

    def test_position_is_found_under_the_no_slash_symbol_and_parsed_from_strings(self):
        self.client.positions = [make_position("ETHUSD", qty="1"), make_position("BTCUSD")]
        p = self.broker.get_position()

        self.assertEqual((p.qty, p.avg_entry_price, p.current_price, p.unrealized_pl),
                         (0.002, 50000.0, 51000.0, 2.0))

    def test_no_btc_position_returns_none(self):
        self.client.positions = [make_position("ETHUSD")]
        self.assertIsNone(self.broker.get_position())
        self.client.positions = []
        self.assertIsNone(self.broker.get_position())

    def test_network_failures_become_broker_errors_not_crashes_or_none(self):
        for exc in (requests.exceptions.ReadTimeout("slow"), requests.exceptions.ConnectionError("down"),
                    api_error(500), api_error(429, "rate limited")):
            self.client.raise_on = {"get_all_positions": exc}
            with self.assertRaises(BrokerError):
                self.broker.get_position()


class TestOrderLookups(unittest.TestCase):
    def setUp(self):
        self.client = ScriptedClient()
        self.broker = AlpacaBroker(self.client)

    def test_open_orders_are_filtered_to_btc_and_use_the_open_status_filter(self):
        self.client.orders = [make_order("BTC/USD", cid="a"), make_order("ETH/USD", cid="b")]
        orders = self.broker.get_open_orders()

        self.assertEqual([o.client_order_id for o in orders], ["a"])
        self.assertEqual(str(self.client.last_orders_filter.status.value), "open")

    def test_filled_order_is_converted_with_real_numbers(self):
        when = NOW + timedelta(seconds=5)
        o = make_order(status=OrderStatus.FILLED, qty="0.002", filled_qty="0.002",
                       filled_avg_price="50123.5", filled_at=when, cid="c9")
        self.client.by_id[str(o.id)] = o

        got = self.broker.get_order(str(o.id))

        self.assertEqual(got.status, "filled")
        self.assertEqual(got.side, "buy")
        self.assertEqual((got.filled_qty, got.filled_avg_price), (0.002, 50123.5))
        self.assertAlmostEqual(got.filled_at, when.timestamp())

    def test_every_broker_status_maps_to_a_lowercase_name(self):
        for status in OrderStatus:
            o = make_order(status=status)
            self.assertEqual(AlpacaBroker._to_order(o).status, status.value.lower())

    def test_partially_filled_order_keeps_partial_numbers(self):
        o = make_order(status=OrderStatus.PARTIALLY_FILLED, notional="100", filled_qty="0.0004",
                       filled_avg_price="50000")
        info = AlpacaBroker._to_order(o)
        self.assertEqual(info.status, "partially_filled")
        self.assertEqual(info.filled_qty, 0.0004)

    def test_not_found_is_none_but_other_failures_are_uncertain(self):
        self.assertIsNone(self.broker.get_order(str(uuid.uuid4())))
        self.assertIsNone(self.broker.get_order_by_client_id("nope"))

        for exc in (api_error(500), requests.exceptions.ReadTimeout("slow"), api_error(403)):
            self.client.raise_on = {"get_order_by_client_id": exc, "get_order_by_id": exc}
            with self.assertRaises(BrokerError):
                self.broker.get_order_by_client_id("x")
            with self.assertRaises(BrokerError):
                self.broker.get_order(str(uuid.uuid4()))


class TestSubmitAndCancel(unittest.TestCase):
    def setUp(self):
        self.client = ScriptedClient()
        self.broker = AlpacaBroker(self.client)

    def test_buy_request_has_the_right_shape(self):
        self.client.submit_result = make_order(cid="v8-entry-1", notional="100")
        info = self.broker.submit_market_buy(100.0, "v8-entry-1")

        req = self.client.submitted[0]
        self.assertEqual((req.symbol, req.notional, req.qty, req.client_order_id),
                         ("BTC/USD", 100.0, None, "v8-entry-1"))
        self.assertEqual(req.side, OrderSide.BUY)
        self.assertEqual(req.time_in_force, TimeInForce.GTC)
        self.assertEqual(info.status, "new")

    def test_notional_is_rounded_to_cents(self):
        self.client.submit_result = make_order(notional="12.35")
        self.broker.submit_market_buy(12.3456789, "c")
        self.assertEqual(self.client.submitted[0].notional, 12.35)

    def test_sell_request_uses_quantity(self):
        self.client.submit_result = make_order(side=OrderSide.SELL, qty="0.002")
        self.broker.submit_market_sell(0.002, "v8-exit-1")

        req = self.client.submitted[0]
        self.assertEqual((req.qty, req.notional, req.side), (0.002, None, OrderSide.SELL))

    def test_definite_rejections_vs_uncertain_failures(self):
        for code in (400, 403, 422):
            self.client.raise_on = {"submit_order": api_error(code, "insufficient balance")}
            with self.assertRaises(OrderRejected):
                self.broker.submit_market_buy(100.0, "c")

        # A timeout or a 5xx MAY have reached the broker: that must stay "uncertain".
        for exc in (requests.exceptions.ReadTimeout("slow"), api_error(500), api_error(503), api_error(429)):
            self.client.raise_on = {"submit_order": exc}
            with self.assertRaises(BrokerError):
                self.broker.submit_market_buy(100.0, "c")

    def test_cancel_outcomes(self):
        self.assertTrue(self.broker.cancel_order(str(uuid.uuid4())))

        for code in (404, 422):                      # already gone / already terminal
            self.client.raise_on = {"cancel_order_by_id": api_error(code)}
            self.assertFalse(self.broker.cancel_order("x"))

        self.client.raise_on = {"cancel_order_by_id": api_error(500)}
        with self.assertRaises(BrokerError):
            self.broker.cancel_order("x")


# ============================================================
# Full stack: ExecutionManager -> AlpacaBroker -> a fake client returning REAL SDK models
# ============================================================

class SimBackedClient:
    """Wraps SimBroker but speaks alpaca-py: real Order/Position/TradeAccount objects."""

    def __init__(self, sim):
        self.sim = sim

    def _order(self, o):
        avg = o.filled_value / o.filled_qty if o.filled_qty > 0 else None
        return make_order(
            symbol="BTC/USD", side=OrderSide(o.side), status=OrderStatus(o.status), cid=o.cid,
            qty=None if o.qty is None else str(o.qty),
            notional=None if o.notional is None else str(o.notional),
            filled_qty=str(o.filled_qty), filled_avg_price=None if avg is None else str(avg),
            filled_at=datetime.fromtimestamp(o.filled_at, tz=timezone.utc) if o.filled_at else None,
            oid=uuid.UUID(int=int(o.id.split("-")[1])),
        )

    def _find(self, order_id):
        n = uuid.UUID(str(order_id)).int
        return self.sim.orders.get(f"ord-{n}")

    def get_asset(self, symbol):
        from types import SimpleNamespace
        return SimpleNamespace(tradable=True, fractionable=True, min_order_size=0.000000002,
                               min_trade_increment=0.000000001)

    def get_account(self):
        a = self.sim.get_account()
        return make_account(equity=str(a.equity), cash=str(a.cash))

    def get_all_positions(self):
        p = self.sim.get_position()
        if p is None:
            return []
        return [make_position("BTCUSD", qty=str(p.qty), avg=str(p.avg_entry_price),
                              price=str(p.current_price), pl=str(p.unrealized_pl))]

    def get_orders(self, filter=None):
        return [self._order(o) for o in self.sim.orders.values() if o.status in ("new", "partially_filled", "pending_cancel")]

    def get_order_by_id(self, order_id):
        o = self._find(order_id)
        if o is None:
            raise api_error(404)
        return self._order(o)

    def get_order_by_client_id(self, client_id):
        o = self.sim.by_cid.get(client_id)
        if o is None:
            raise api_error(404)
        return self._order(o)

    def submit_order(self, req):
        if req.side == OrderSide.BUY:
            info = self.sim.submit_market_buy(req.notional, req.client_order_id)
        else:
            info = self.sim.submit_market_sell(req.qty, req.client_order_id)
        return self._order(self.sim.orders[info.id])

    def cancel_order_by_id(self, order_id):
        o = self._find(order_id)
        if o is None:
            raise api_error(404)
        if not self.sim.cancel_order(o.id):
            raise api_error(422, "order not cancelable")


class TestFullStack(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.clock = FakeClock()
        self.sim = SimBroker(clock=self.clock)
        self.broker = AlpacaBroker(SimBackedClient(self.sim))
        self.state = {}

        def save():
            (self.dir / "s.json").write_text(json.dumps(self.state))

        self.mgr = ExecutionManager(self.broker, self.state, save, ExecConfig(), self.clock,
                                    fills_file=str(self.dir / "f.csv"), trades_file=str(self.dir / "t.csv"))

    def test_entry_then_exit_round_trip_through_the_real_adapter(self):
        self.sim.slippage = 0.001
        self.mgr.submit_entry(1000.0)
        self.mgr.reconcile()

        self.assertAlmostEqual(self.mgr.ledger["avg_cost"], 50050.0, places=3)
        self.assertEqual(self.mgr.flags["untracked_orders"], [])

        self.clock.advance(120)
        self.mgr.reconcile()
        self.assertFalse(self.mgr.flags["position_mismatch"], "broker position matches the ledger")

        self.mgr.submit_exit(self.mgr.ledger["qty"], "test")
        self.mgr.reconcile()

        self.assertIsNone(self.mgr.position_view())
        self.assertFalse(self.mgr.has_unresolved())

        rows = (self.dir / "t.csv").read_text().strip().splitlines()
        self.assertEqual(len(rows), 2)                     # header + one exit fill

    def test_partial_fill_and_cancel_through_the_real_adapter(self):
        self.sim.fill_mode = "partial"
        cid = self.mgr.submit_entry(1000.0)
        self.mgr.reconcile()
        rec = self.mgr.orders[cid]

        self.assertEqual(rec["status"], "partially_filled")
        self.assertAlmostEqual(self.mgr.ledger["qty"] * 50000, 400.0, places=2)

        self.clock.advance(400)
        self.mgr.reconcile()                               # stale -> cancel via cancel_order_by_id
        self.mgr.reconcile()

        self.assertTrue(rec["resolved"])
        self.assertEqual(rec["final_status"], "canceled")
        self.assertAlmostEqual(self.mgr.ledger["qty"] * 50000, 400.0, places=2)


# ============================================================
# Market data
# ============================================================

class FakeDataClient:
    def __init__(self, df):
        self.df = df
        self.requests = []

    @staticmethod
    def _utc(ts):
        ts = pd.Timestamp(ts)
        return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")

    def get_crypto_bars(self, request):
        self.requests.append(request)          # alpaca-py stores request times as naive UTC
        stamps = self.df.index.get_level_values("timestamp")
        df = self.df[(stamps >= self._utc(request.start)) & (stamps <= self._utc(request.end))]
        return type("BarSet", (), {"df": df})()


def alpaca_style_bars(hours, skip=(), end=None):
    """Looks like BarSet.df: MultiIndex (symbol, timestamp) plus trade_count and vwap columns."""
    end = end or datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    stamps = [end - timedelta(hours=h) for h in range(hours, 0, -1)]      # last bar = most recent COMPLETE hour
    stamps = [t for i, t in enumerate(stamps) if i not in skip]

    rows = []
    for i, t in enumerate(stamps):
        px = 50000 + i
        rows.append((px, px + 5, px - 5, px + 1, 1.5, 10, px))

    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume", "trade_count", "vwap"])
    df.index = pd.MultiIndex.from_arrays([["BTC/USD"] * len(stamps), pd.DatetimeIndex(stamps)],
                                         names=["symbol", "timestamp"])
    return df


class TestMarketData(unittest.TestCase):
    def test_bars_are_flattened_and_the_unfinished_hour_is_dropped(self):
        raw = alpaca_style_bars(48)
        now = datetime.now(timezone.utc)
        in_progress = now.replace(minute=0, second=0, microsecond=0)

        extra = raw.iloc[[-1]].copy()
        extra.index = pd.MultiIndex.from_arrays([["BTC/USD"], pd.DatetimeIndex([in_progress])], names=["symbol", "timestamp"])
        raw = pd.concat([raw, extra])

        data = AlpacaData(client=FakeDataClient(raw), days=3)
        latest = data.latest_bar_time()

        self.assertEqual(latest, in_progress - timedelta(hours=1))

    def test_history_has_the_expected_columns_and_no_gaps(self):
        raw = alpaca_style_bars(100, skip=(10, 11, 40))          # Alpaca omits hours with no trades
        hist = AlpacaData(client=FakeDataClient(raw), days=10).history()

        self.assertEqual(list(hist.columns), ["open", "high", "low", "close", "volume", "_gap"])
        self.assertEqual(len(hist), 100)
        self.assertTrue((hist.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all())
        self.assertEqual(hist["volume"].iloc[10], 0.0)           # gap hour: no volume...
        self.assertEqual(hist["close"].iloc[10], hist["close"].iloc[9])   # ...price carried forward

    def test_history_refreshes_incrementally_instead_of_redownloading(self):
        raw = alpaca_style_bars(200)
        client = FakeDataClient(raw)
        data = AlpacaData(client=client, days=30)

        first = data.history()
        data.history()

        full_span = client.requests[0].end - client.requests[0].start
        refresh_span = client.requests[1].end - client.requests[1].start
        self.assertGreater(full_span, timedelta(days=29))
        self.assertLess(refresh_span, timedelta(hours=10))
        self.assertEqual(len(first), len(data._cache))

    def test_regularize_handles_duplicates_and_empty_input(self):
        idx = pd.DatetimeIndex(["2026-01-01 00:00", "2026-01-01 00:00", "2026-01-01 03:00"], tz="UTC")
        df = pd.DataFrame({"open": [1, 2, 3], "high": [1, 2, 3], "low": [1, 2, 3], "close": [1, 2, 3], "volume": [1, 1, 1]}, index=idx)
        out = regularize_hourly(df)

        self.assertEqual(len(out), 4)
        self.assertEqual(out["close"].iloc[0], 2)                # duplicate: last one wins
        self.assertIsNone(regularize_hourly(None))


if __name__ == "__main__":
    unittest.main()
