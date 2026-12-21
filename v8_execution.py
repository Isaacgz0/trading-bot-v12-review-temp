import csv
import logging
import math
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("BTCBot")


class BrokerError(Exception):
    """The broker operation may or may not have happened."""


class OrderRejected(Exception):
    """The broker definitely rejected the operation."""


@dataclass
class OrderInfo:
    id: str
    client_order_id: str
    side: str
    status: str
    filled_qty: float = 0.0
    filled_avg_price: float = None
    filled_at: float = None
    qty: float = None
    notional: float = None


@dataclass
class PositionInfo:
    qty: float
    avg_entry_price: float
    current_price: float
    unrealized_pl: float = 0.0


@dataclass
class AccountInfo:
    equity: float
    cash: float
    active: bool = True


TERMINAL = {
    "filled", "canceled", "expired", "rejected", "done_for_day"
}


@dataclass
class ExecConfig:
    fee_rate: float = 0.0025
    slippage_rate: float = 0.0005
    dust_usd: float = 1.0
    stale_entry_seconds: float = 300
    cancel_retry_seconds: float = 60
    exit_alert_seconds: float = 600
    missing_confirmations: int = 3
    missing_min_seconds: float = 120
    mismatch_confirmations: int = 2
    post_fill_grace_seconds: float = 60
    late_order_check_seconds: float = 60
    position_error_retry_seconds: float = 30
    fee_adjust_max_fraction: float = 0.01   # ledger may shrink to the broker's qty if within 1%


def _iso(epoch):
    return datetime.fromtimestamp(
        epoch, tz=timezone.utc
    ).isoformat()


def new_ledger():
    return {
        "qty": 0.0,
        "avg_cost": 0.0,
        "entry_time": None,
        "peak_price": None,
        "last_fill_time": 0.0,
        "tag": None,
    }


FILLS_HEADER = [
    "key", "time_utc", "order_id", "client_order_id",
    "kind", "side", "fill_qty", "fill_price",
    "cumulative_qty", "order_status",
]

TRADES_HEADER = [
    "key", "closed_utc", "reason", "tag", "order_id",
    "qty", "entry_avg_cost", "exit_price", "held_hours",
    "gross_pnl", "est_fees", "est_slippage",
    "est_net_pnl", "ledger_qty_after",
]


def _file_has_key(path, key):
    p = Path(path)
    if not p.exists():
        return False

    with p.open("r", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        return any(row and row[0] == key for row in reader)


def _append_row(path, header, row):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()

    with p.open("a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(header)
        writer.writerow(row)
        f.flush()


class AlpacaBroker:
    """Thin adapter. Caller must construct TradingClient with paper=True."""

    def __init__(self, trading_client, symbol="BTC/USD"):
        self.client = trading_client
        self.symbol = symbol
        self.norm = symbol.replace("/", "").upper()

    @staticmethod
    def _name(value):
        return getattr(value, "value", str(value)).lower().split(".")[-1]

    @classmethod
    def _to_order(cls, o):
        filled_at = getattr(o, "filled_at", None)
        return OrderInfo(
            id=str(o.id),
            client_order_id=str(getattr(o, "client_order_id", "") or ""),
            side=cls._name(o.side),
            status=cls._name(o.status),
            filled_qty=float(getattr(o, "filled_qty", 0) or 0),
            filled_avg_price=(
                float(o.filled_avg_price)
                if getattr(o, "filled_avg_price", None) else None
            ),
            filled_at=filled_at.timestamp() if filled_at else None,
            qty=float(o.qty) if getattr(o, "qty", None) else None,
            notional=float(o.notional) if getattr(o, "notional", None) else None,
        )

    def _guard(self, fn, *args, not_found_ok=False,
               reject_codes=(), **kwargs):
        try:
            from alpaca.common.exceptions import APIError
        except Exception as exc:
            raise BrokerError("Alpaca SDK import failed") from exc

        try:
            return fn(*args, **kwargs)
        except APIError as exc:
            code = getattr(exc, "status_code", None)
            if code == 404 and not_found_ok:
                return None
            if code in reject_codes:
                raise OrderRejected(str(exc)) from exc
            raise BrokerError(str(exc)) from exc
        except Exception as exc:
            raise BrokerError(str(exc)) from exc

    def get_account(self):
        a = self._guard(self.client.get_account)
        status = self._name(a.status)
        return AccountInfo(
            equity=float(a.equity),
            cash=float(a.cash),
            active=status == "active",
        )

    def get_position(self):
        positions = self._guard(self.client.get_all_positions)
        for p in positions:
            if p.symbol.replace("/", "").upper() == self.norm:
                return PositionInfo(
                    qty=float(p.qty),
                    avg_entry_price=float(p.avg_entry_price),
                    current_price=float(p.current_price),
                    unrealized_pl=float(p.unrealized_pl),
                )
        return None

    def get_open_orders(self):
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        orders = self._guard(
            self.client.get_orders,
            filter=GetOrdersRequest(status=QueryOrderStatus.OPEN),
        )
        return [
            self._to_order(o) for o in orders
            if o.symbol.replace("/", "").upper() == self.norm
        ]

    def get_order(self, order_id):
        o = self._guard(
            self.client.get_order_by_id, order_id, not_found_ok=True
        )
        return self._to_order(o) if o else None

    def get_order_by_client_id(self, client_order_id):
        o = self._guard(
            self.client.get_order_by_client_id,
            client_order_id,
            not_found_ok=True,
        )
        return self._to_order(o) if o else None

    def _submit(self, **kwargs):
        from alpaca.trading.enums import TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        request = MarketOrderRequest(
            symbol=self.symbol,
            time_in_force=TimeInForce.GTC,
            **kwargs,
        )
        order = self._guard(
            self.client.submit_order,
            request,
            reject_codes=(400, 403, 422),
        )
        return self._to_order(order)

    def submit_market_buy(self, notional, client_order_id):
        from alpaca.trading.enums import OrderSide
        return self._submit(
            notional=round(float(notional), 2),
            side=OrderSide.BUY,
            client_order_id=client_order_id,
        )

    def submit_market_sell(self, qty, client_order_id):
        from alpaca.trading.enums import OrderSide
        return self._submit(
            qty=float(qty),
            side=OrderSide.SELL,
            client_order_id=client_order_id,
        )

    def cancel_order(self, order_id):
        try:
            from alpaca.common.exceptions import APIError
            self.client.cancel_order_by_id(order_id)
            return True
        except APIError as exc:
            if getattr(exc, "status_code", None) in (404, 422):
                return False
            raise BrokerError(str(exc)) from exc
        except Exception as exc:
            raise BrokerError(str(exc)) from exc


class ExecutionManager:
    def __init__(
        self, broker, state, save_state, cfg=None, clock=time.time,
        fills_file="fills.csv", trades_file="trades.csv"
    ):
        self.broker = broker
        self.state = state
        self._save = save_state
        self.cfg = cfg or ExecConfig()
        self.clock = clock
        self.fills_file = fills_file
        self.trades_file = trades_file

        self.state.setdefault("orders", {})
        self.state.setdefault("ledger", new_ledger())
        self.state.setdefault("outbox", [])
        self.state.setdefault("last_late_scan", 0.0)

        self.flags = {
            "untracked_orders": [],
            "position_mismatch": False,
            "uncertain_orders": False,
            "position_uncertain": False,
            "broker_uncertain": False,
        }

        self.last_price = None
        self._mismatch_count = 0
        self._position_error_at = 0.0

    @property
    def ledger(self):
        return self.state["ledger"]

    @property
    def orders(self):
        return self.state["orders"]

    def unresolved(self):
        return [r for r in self.orders.values() if not r["resolved"]]

    def has_unresolved(self):
        return bool(self.unresolved())

    def entries_allowed(self):
        return (
            not self.has_unresolved()
            and not self.flags["untracked_orders"]
            and not self.flags["position_mismatch"]
            and not self.flags["uncertain_orders"]
            and not self.flags["position_uncertain"]
            and not self.flags["broker_uncertain"]
        )

    def position_view(self):
        if self.flags["position_uncertain"]:
            raise BrokerError("Position state is uncertain")

        pos = self.broker.get_position()
        if pos is not None:
            self.last_price = pos.current_price

        price = self.last_price or self.ledger["avg_cost"] or 0.0
        L = self.ledger

        if L["qty"] * price < self.cfg.dust_usd:
            return None

        return {
            "qty": L["qty"],
            "avg_cost": L["avg_cost"],
            "price": price,
            "entry_time": L["entry_time"],
            "peak_price": L["peak_price"],
            "tag": L["tag"],
            "broker_qty": pos.qty if pos else 0.0,
        }

    def update_peak(self, price):
        L = self.ledger
        if L["peak_price"] is None or price > L["peak_price"]:
            L["peak_price"] = float(price)
            self._save()

    # ---------- durable journal outbox ----------

    def _queue(self, path, header, key, row):
        if any(x["key"] == key for x in self.state["outbox"]):
            return
        self.state["outbox"].append({
            "file": str(path),
            "header": header,
            "key": key,
            "row": row,
        })

    def flush_outbox(self):
        outbox = self.state["outbox"]
        if not outbox:
            return

        # Remove from state only after the CSV write is confirmed.
        for item in list(outbox):
            try:
                if not _file_has_key(item["file"], item["key"]):
                    _append_row(item["file"], item["header"], item["row"])
            except OSError as exc:
                # Typically Windows with the CSV open in Excel. The row stays queued and is retried.
                log.warning("Could not write %s (%s). Is it open in Excel? The row is kept and will be retried.",
                            item["file"], exc)
                return

            outbox.remove(item)
            self._save()

    # ---------- order creation ----------

    def _new_record(self, kind, side, reason, tag):
        now = self.clock()
        cid = f"v85-{kind}-{uuid.uuid4().hex}"

        rec = {
            "client_order_id": cid,
            "broker_order_id": None,
            "kind": kind,
            "side": side,
            "reason": reason,
            "tag": tag,
            "requested_notional": None,
            "requested_qty": None,
            "submitted_at": now,
            "status": "intent",
            "resolved": False,
            "final_status": None,
            "uncertain": False,
            "applied_qty": 0.0,
            "applied_value": 0.0,
            "filled_qty": 0.0,
            "avg_fill_price": None,
            "remaining_qty": None,
            "remaining_notional": None,
            "cancel_requested_at": None,
            "missing_checks": 0,
            "first_missing_at": None,
            "last_missing_at": None,
            "last_late_check": 0.0,
            "alerted_at": None,
        }
        self.orders[cid] = rec
        return rec

    def _send(self, rec, fn):
        self._save()  # persist intent before network call

        try:
            order = fn()
        except OrderRejected as exc:
            rec["resolved"] = True
            rec["final_status"] = "rejected"
            rec["status"] = "rejected"
            rec["reject_reason"] = str(exc)
            self._save()
            return rec["client_order_id"]
        except BrokerError:
            rec["uncertain"] = True
            self.flags["uncertain_orders"] = True
            self._save()
            log.exception("Uncertain submission: %s", rec["client_order_id"])
            return rec["client_order_id"]

        self._absorb(rec, order)
        self._save()
        return rec["client_order_id"]

    def submit_entry(self, notional, reason="model_entry", tag=None):
        if not self.entries_allowed():
            log.warning("Entry refused: execution state is not safe.")
            return None

        notional = float(notional)
        if not math.isfinite(notional) or notional <= 0:
            raise ValueError("notional must be a positive finite number")

        rec = self._new_record("entry", "buy", reason, tag)
        rec["requested_notional"] = round(notional, 2)
        rec["remaining_notional"] = rec["requested_notional"]

        return self._send(
            rec,
            lambda: self.broker.submit_market_buy(
                rec["requested_notional"], rec["client_order_id"]
            ),
        )

    def submit_exit(self, qty, reason):
        if not self.entries_allowed():
            log.warning("Exit refused: unresolved execution state.")
            return None

        qty = min(float(qty), float(self.ledger["qty"]))

        # Never ask to sell more than the broker says we hold. Crypto fees can be taken out of
        # the BTC received on a buy, leaving the position slightly smaller than the order's
        # filled quantity. Selling the larger number would be rejected for insufficient balance.
        try:
            pos = self.broker.get_position()
        except BrokerError:
            self.flags["position_uncertain"] = True
            return None

        if pos is None:
            return None

        qty = min(qty, float(pos.qty))
        qty = math.floor(qty * 1e9) / 1e9

        if not math.isfinite(qty) or qty <= 0:
            return None

        rec = self._new_record("exit", "sell", reason, None)
        rec["requested_qty"] = qty
        rec["remaining_qty"] = qty

        return self._send(
            rec,
            lambda: self.broker.submit_market_sell(
                qty, rec["client_order_id"]
            ),
        )

    # ---------- cancellation ----------

    def _request_cancel(self, rec):
        if not rec.get("broker_order_id"):
            return

        now = self.clock()
        last = rec.get("cancel_requested_at")

        if last is not None and now - last < self.cfg.cancel_retry_seconds:
            return

        try:
            self.broker.cancel_order(rec["broker_order_id"])
            rec["cancel_requested_at"] = now
            self._save()
        except BrokerError:
            log.exception("Cancel request failed; order remains unresolved.")

    def cancel_open_entries(self):
        for rec in self.unresolved():
            if rec["kind"] == "entry":
                self._request_cancel(rec)

        for order in list(self.flags["untracked_orders"]):
            if order.side == "buy":
                try:
                    self.broker.cancel_order(order.id)
                except BrokerError:
                    log.exception("Could not cancel untracked buy.")

    # ---------- reconciliation ----------

    def reconcile(self):
        self.flush_outbox()

        self.flags["uncertain_orders"] = False
        self.flags["broker_uncertain"] = False

        for rec in list(self.unresolved()):
            self._reconcile_one(rec)

        # Re-query written-off orders. A timeout is not proof an order
        # vanished into another dimension. Brokers are occasionally late.
        self._scan_written_off_orders()

        self.flags["uncertain_orders"] = any(
            r.get("uncertain") for r in self.unresolved()
        )

        self._check_untracked()
        self._check_position()
        self.flush_outbox()

    def _lookup(self, rec):
        if rec.get("broker_order_id"):
            return self.broker.get_order(rec["broker_order_id"])
        return self.broker.get_order_by_client_id(rec["client_order_id"])

    def _reconcile_one(self, rec):
        try:
            order = self._lookup(rec)
        except BrokerError:
            rec["uncertain"] = True
            self._save()
            return

        now = self.clock()

        if order is None:
            if rec.get("broker_order_id"):
                rec["uncertain"] = True
                self._save()
                return

            rec["missing_checks"] += 1
            rec["first_missing_at"] = (
                rec["first_missing_at"] or now
            )
            rec["last_missing_at"] = now

            confirmed = (
                rec["missing_checks"] >= self.cfg.missing_confirmations
                and now - rec["first_missing_at"] >= self.cfg.missing_min_seconds
                and now - rec["submitted_at"] >= self.cfg.missing_min_seconds
            )

            if confirmed:
                rec["resolved"] = True
                rec["final_status"] = "never_arrived"
                rec["status"] = "never_arrived"
                rec["uncertain"] = False
                rec["last_late_check"] = now
                log.warning("Order confirmed absent for now: %s",
                            rec["client_order_id"])

            self._save()
            return

        # An order previously marked absent can still appear later.
        if rec["resolved"]:
            log.critical("Previously resolved order reappeared: %s",
                         rec["client_order_id"])
            rec["resolved"] = False
            rec["final_status"] = None

        rec["uncertain"] = False
        rec["missing_checks"] = 0
        rec["first_missing_at"] = None
        rec["last_missing_at"] = None

        self._absorb(rec, order)

        if not rec["resolved"]:
            age = now - rec["submitted_at"]

            if rec["kind"] == "entry" and age >= self.cfg.stale_entry_seconds:
                self._request_cancel(rec)

            elif rec["kind"] == "exit" and age >= self.cfg.exit_alert_seconds:
                if rec["alerted_at"] is None or now - rec["alerted_at"] > 600:
                    rec["alerted_at"] = now
                    log.critical("Exit order remains open: %s",
                                 rec["client_order_id"])

        self._save()

    def _scan_written_off_orders(self):
        now = self.clock()

        for rec in self.orders.values():
            if rec["final_status"] != "never_arrived":
                continue

            if now - rec.get("last_late_check", 0) < self.cfg.late_order_check_seconds:
                continue

            rec["last_late_check"] = now

            try:
                order = self.broker.get_order_by_client_id(
                    rec["client_order_id"]
                )
            except BrokerError:
                self.flags["uncertain_orders"] = True
                rec["uncertain"] = True
                self._save()
                continue

            if order is not None:
                log.critical("Late-arriving order detected: %s",
                             rec["client_order_id"])
                rec["resolved"] = False
                rec["final_status"] = None
                self._absorb(rec, order)

            self._save()

    def _absorb(self, rec, order):
        rec["broker_order_id"] = order.id
        rec["status"] = order.status
        rec["uncertain"] = False

        self._apply_fills(rec, order)

        if order.status in TERMINAL:
            fully_applied = (
                float(rec["applied_qty"])
                >= float(order.filled_qty or 0.0) - 1e-12
            )

            if fully_applied:
                rec["resolved"] = True
                rec["final_status"] = order.status
                self._clear_fee_residue(rec, order)
            else:
                # Do not write off an order whose fills never reached the ledger.
                rec["uncertain"] = True
                log.error(
                    "Order %s is %s but part of its fill is unapplied. "
                    "Staying unresolved until the fill can be recorded.",
                    rec["client_order_id"], order.status,
                )

    def _clear_fee_residue(self, rec, order):
        """
        We sell what the BROKER holds. If the ledger (built from order fills) held slightly more
        because fees were taken in BTC, a fully filled exit leaves a small phantom remainder.
        Clear it, but only when it is fee-sized relative to what was just sold.
        """
        if rec["kind"] != "exit" or order.status != "filled":
            return

        leftover = float(self.ledger["qty"])
        sold = float(rec["applied_qty"])

        if leftover <= 0 or sold <= 0:
            return

        if leftover <= self.cfg.fee_adjust_max_fraction * (sold + leftover):
            log.warning(
                "Exit fully filled but the ledger kept %.9f BTC (%.3f%% of the position). "
                "Fee-sized residue: clearing it.", leftover, leftover / (sold + leftover) * 100,
            )
            self.ledger.update(new_ledger())
            self._save()

    def _apply_fills(self, rec, order):
        new_qty = float(order.filled_qty or 0.0)
        old_qty = float(rec["applied_qty"])

        if new_qty < old_qty - 1e-12:
            log.critical("Broker cumulative fill quantity went backwards.")
            rec["uncertain"] = True
            return

        dq = new_qty - old_qty
        if dq <= 1e-12:
            return

        avg = float(order.filled_avg_price or 0.0)
        if avg <= 0:
            rec["uncertain"] = True
            log.error("Fill has no valid average price.")
            return

        total_value = new_qty * avg
        delta_value = total_value - rec["applied_value"]
        fill_price = delta_value / dq

        if not math.isfinite(fill_price) or fill_price <= 0:
            rec["uncertain"] = True
            return

        fill_time = order.filled_at or self.clock()
        L = self.ledger

        if rec["side"] == "buy":
            old_position_qty = L["qty"]
            total_qty = old_position_qty + dq

            L["avg_cost"] = (
                old_position_qty * L["avg_cost"] + dq * fill_price
            ) / total_qty
            L["qty"] = total_qty

            if old_position_qty * fill_price < self.cfg.dust_usd:
                L["entry_time"] = fill_time
                L["peak_price"] = fill_price
                L["tag"] = rec.get("tag")
            else:
                L["peak_price"] = max(
                    L["peak_price"] or fill_price, fill_price
                )

        else:
            sell_qty = min(dq, L["qty"])
            if dq > L["qty"] + 1e-9:
                log.critical("Sell fills exceed the tracked position.")
                rec["uncertain"] = True

            cost = L["avg_cost"]
            gross = (fill_price - cost) * sell_qty
            fees = self.cfg.fee_rate * (cost + fill_price) * sell_qty
            slippage = self.cfg.slippage_rate * (
                cost + fill_price
            ) * sell_qty
            net = gross - fees - slippage

            held = ""
            if L["entry_time"]:
                held = round(
                    (fill_time - float(L["entry_time"])) / 3600, 2
                )

            old_tag = L["tag"]
            L["qty"] = max(L["qty"] - sell_qty, 0.0)

            if L["qty"] * fill_price < self.cfg.dust_usd:
                L.update(new_ledger())

            key = f"{order.id}:{new_qty:.9f}"
            self._queue(
                self.trades_file, TRADES_HEADER, key,
                [
                    key, _iso(fill_time), rec["reason"], old_tag,
                    order.id, round(sell_qty, 9), round(cost, 4),
                    round(fill_price, 4), held, round(gross, 4),
                    round(fees, 4), round(slippage, 4),
                    round(net, 4), round(L["qty"], 9),
                ],
            )

        L["last_fill_time"] = self.clock()

        rec["applied_qty"] = new_qty
        rec["applied_value"] = total_value
        rec["filled_qty"] = new_qty
        rec["avg_fill_price"] = avg

        if rec["requested_qty"] is not None:
            rec["remaining_qty"] = max(
                rec["requested_qty"] - new_qty, 0.0
            )

        if rec["requested_notional"] is not None:
            rec["remaining_notional"] = max(
                rec["requested_notional"] - total_value, 0.0
            )

        key = f"{order.id}:{new_qty:.9f}"
        self._queue(
            self.fills_file, FILLS_HEADER, key,
            [
                key, _iso(fill_time), order.id, rec["client_order_id"],
                rec["kind"], rec["side"], round(dq, 9),
                round(fill_price, 4), round(new_qty, 9), order.status,
            ],
        )
        self._save()

    # ---------- untracked orders ----------

    def _check_untracked(self):
        try:
            open_orders = self.broker.get_open_orders()
        except BrokerError:
            self.flags["uncertain_orders"] = True
            self.flags["broker_uncertain"] = True
            return

        untracked = []

        for order in open_orders:
            rec = self.orders.get(order.client_order_id)

            if rec is None:
                untracked.append(order)
                continue

            if rec["resolved"]:
                rec["resolved"] = False
                rec["final_status"] = None
                self._absorb(rec, order)
                self._save()

        self.flags["untracked_orders"] = untracked

    # ---------- position reconciliation ----------

    def _check_position(self):
        if self.has_unresolved() or self.flags["untracked_orders"]:
            self._mismatch_count = 0
            return

        try:
            pos = self.broker.get_position()
        except BrokerError:
            self.flags["position_uncertain"] = True
            self._position_error_at = self.clock()
            log.error("Position lookup failed. Entries blocked.")
            return

        self.flags["position_uncertain"] = False
        now = self.clock()

        if now - self.ledger["last_fill_time"] < self.cfg.post_fill_grace_seconds:
            return

        if pos is not None:
            self.last_price = pos.current_price

        price = self.last_price or self.ledger["avg_cost"] or 0.0
        broker_qty = pos.qty if pos else 0.0

        # A broker holding slightly LESS than our fills is the signature of fees paid in BTC.
        # Follow the broker for small gaps. Large gaps are still treated as a mismatch.
        L = self.ledger
        if 0 < broker_qty < L["qty"]:
            shortfall = (L["qty"] - broker_qty) / L["qty"]

            if shortfall <= self.cfg.fee_adjust_max_fraction:
                log.warning(
                    "Ledger qty %.9f is %.3f%% above the broker's %.9f (fees taken in BTC?). "
                    "Adjusting the ledger to the broker.",
                    L["qty"], shortfall * 100, broker_qty,
                )
                L["qty"] = broker_qty
                self._save()

        difference_usd = abs(broker_qty - self.ledger["qty"]) * price

        if difference_usd <= self.cfg.dust_usd:
            self._mismatch_count = 0
            self.flags["position_mismatch"] = False
            return

        self._mismatch_count += 1

        if self._mismatch_count >= self.cfg.mismatch_confirmations:
            self.flags["position_mismatch"] = True
            log.critical(
                "POSITION MISMATCH: broker %.9f vs ledger %.9f",
                broker_qty, self.ledger["qty"],
            )

    def adopt_broker_position(self):
        pos = self.broker.get_position()
        L = self.ledger
        L.update(new_ledger())

        if pos is not None and pos.qty * pos.current_price >= self.cfg.dust_usd:
            L["qty"] = pos.qty
            L["avg_cost"] = pos.avg_entry_price
            L["entry_time"] = self.clock()
            L["peak_price"] = pos.current_price
            L["tag"] = "adopted"

        L["last_fill_time"] = self.clock()
        self._mismatch_count = 0
        self.flags["position_mismatch"] = False
        self.flags["position_uncertain"] = False
        self._save()

    # ---------- safe flatten ----------

    def flatten_if_safe(self, reason):
        if self.has_unresolved():
            self.cancel_open_entries()
            return "waiting_for_orders"

        if self.flags["untracked_orders"]:
            self.cancel_open_entries()
            return "waiting_for_untracked_orders"

        if (
            self.flags["uncertain_orders"]
            or self.flags["position_uncertain"]
            or self.flags["broker_uncertain"]
        ):
            return "waiting_for_broker"

        try:
            pos = self.broker.get_position()
        except BrokerError:
            self.flags["position_uncertain"] = True
            return "waiting_for_broker"

        if pos is None or pos.qty * pos.current_price < self.cfg.dust_usd:
            return "flat"

        cid = self.submit_exit(pos.qty, reason)

        if cid:
            return "exit_submitted"

        if self.flags["position_mismatch"] or self.ledger["qty"] <= 0:
            # The broker holds something the ledger does not own. We do not
            # sell positions we didn't open unless the operator adopts them.
            return "blocked_position_mismatch"

        return "waiting_for_orders"
