"""
Simulated broker for testing the execution layer without a network.

Behaviours you can switch on:
  fill_mode   "instant" | "partial" | "hold"
  fail_next_submit  "lost_before" (request never reaches the broker, client sees a timeout)
                    "lost_after"  (broker gets and processes it, client sees a timeout)
                    "reject"      (broker refuses it)
  lookup_fail True  -> every order lookup raises BrokerError
  cancel_delay True -> cancel goes through pending_cancel first
  slippage          fills happen at price * (1 +/- slippage), not at the quote
"""
import time

from v8_execution import (
    AccountInfo, BrokerError, OrderInfo, OrderRejected, PositionInfo, TERMINAL,
)


class FakeClock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


class _Order:
    def __init__(self, oid, cid, side, qty, notional, ts):
        self.id, self.cid, self.side = oid, cid, side
        self.qty, self.notional = qty, notional
        self.status = "new"
        self.filled_qty = 0.0
        self.filled_value = 0.0
        self.filled_at = None
        self.ts = ts
        self.target_qty = None       # set when first priced


class SimBroker:
    def __init__(self, price=50000.0, cash=100000.0, clock=None):
        self.clock = clock or time.time
        self.price = price
        self.cash = cash
        self.pos_qty = 0.0
        self.pos_cost = 0.0                    # average entry price
        self.orders = {}
        self.by_cid = {}
        self._n = 0

        self.fill_mode = "instant"
        self.partial_first = 0.4               # fraction filled at submit in partial mode
        self.partial_step = 0.3                # fraction per tick() afterwards
        self.fail_next_submit = None
        self.lookup_fail = False
        self.cancel_delay = False
        self.slippage = 0.0
        self.submit_count = 0
        self.asset_fee = 0.0                   # share of every BUY withheld from the BTC received

    # ----- market -----

    def _fill_price(self, side):
        return self.price * (1 + self.slippage) if side == "buy" else self.price * (1 - self.slippage)

    def _fill(self, o, qty):
        """Fill `qty` of order o at the current (slipped) price."""
        qty = min(qty, o.target_qty - o.filled_qty)
        if qty <= 1e-15:
            return

        px = self._fill_price(o.side)

        if o.side == "buy":
            self.cash -= qty * px
            received = qty * (1 - self.asset_fee)         # order reports `qty`, position receives less
            total = self.pos_qty + received
            self.pos_cost = (self.pos_qty * self.pos_cost + qty * px) / total
            self.pos_qty = total
        else:
            qty = min(qty, self.pos_qty)
            self.cash += qty * px
            self.pos_qty -= qty

        o.filled_value += qty * px
        o.filled_qty += qty
        o.filled_at = self.clock()

        if o.filled_qty >= o.target_qty - 1e-12:
            o.status = "filled"
        else:
            o.status = "partially_filled"

    def _first_pricing(self, o):
        if o.side == "buy":
            o.target_qty = o.notional / self._fill_price("buy")
        else:
            o.target_qty = o.qty

    def tick(self):
        """Advance the market: partial orders fill a bit more, delayed cancels complete."""
        for o in self.orders.values():
            if o.status == "pending_cancel":
                o.status = "canceled"
            elif o.status in ("new", "partially_filled") and self.fill_mode == "partial":
                self._fill(o, o.target_qty * self.partial_step)

    def release(self):
        """For 'hold' mode: fill everything still open."""
        for o in self.orders.values():
            if o.status in ("new", "partially_filled"):
                self._fill(o, o.target_qty)

    def manual_buy(self, qty):
        """Someone trades by hand outside the bot."""
        total = self.pos_qty + qty
        self.pos_cost = (self.pos_qty * self.pos_cost + qty * self.price) / total
        self.pos_qty = total
        self.cash -= qty * self.price

    def manual_sell_all(self):
        self.cash += self.pos_qty * self.price
        self.pos_qty = 0.0

    # ----- conversions -----

    def _info(self, o):
        avg = o.filled_value / o.filled_qty if o.filled_qty > 0 else None
        return OrderInfo(
            id=o.id, client_order_id=o.cid, side=o.side, status=o.status,
            filled_qty=o.filled_qty, filled_avg_price=avg, filled_at=o.filled_at,
            qty=o.qty, notional=o.notional,
        )

    # ----- interface used by ExecutionManager -----

    def get_account(self):
        return AccountInfo(equity=self.cash + self.pos_qty * self.price, cash=self.cash, active=True)

    def get_position(self):
        if self.pos_qty < 1e-12:
            return None
        return PositionInfo(
            qty=self.pos_qty, avg_entry_price=self.pos_cost, current_price=self.price,
            unrealized_pl=(self.price - self.pos_cost) * self.pos_qty,
        )

    def get_open_orders(self):
        return [self._info(o) for o in self.orders.values() if o.status not in TERMINAL]

    def get_order(self, order_id):
        if self.lookup_fail:
            raise BrokerError("simulated lookup failure")
        o = self.orders.get(order_id)
        return self._info(o) if o else None

    def get_order_by_client_id(self, client_order_id):
        if self.lookup_fail:
            raise BrokerError("simulated lookup failure")
        o = self.by_cid.get(client_order_id)
        return self._info(o) if o else None

    def _submit(self, side, qty, notional, cid):
        self.submit_count += 1
        mode = self.fail_next_submit
        self.fail_next_submit = None

        if mode == "reject":
            raise OrderRejected("simulated rejection")
        if mode == "lost_before":
            raise BrokerError("simulated timeout (request never arrived)")

        if cid in self.by_cid:
            raise OrderRejected("client_order_id must be unique")

        if side == "sell" and qty > self.pos_qty + 1e-12:
            raise OrderRejected("insufficient balance")

        self._n += 1
        o = _Order(f"ord-{self._n}", cid, side, qty, notional, self.clock())
        self.orders[o.id] = o
        self.by_cid[cid] = o
        self._first_pricing(o)

        if self.fill_mode == "instant":
            self._fill(o, o.target_qty)
        elif self.fill_mode == "partial":
            self._fill(o, o.target_qty * self.partial_first)

        if mode == "lost_after":
            raise BrokerError("simulated timeout (response lost, order DID arrive)")

        return self._info(o)

    def submit_market_buy(self, notional, client_order_id):
        return self._submit("buy", None, notional, client_order_id)

    def submit_market_sell(self, qty, client_order_id):
        return self._submit("sell", qty, None, client_order_id)

    def cancel_order(self, order_id):
        o = self.orders.get(order_id)

        if o is None or o.status in TERMINAL:
            return False

        o.status = "pending_cancel" if self.cancel_delay else "canceled"
        return True
