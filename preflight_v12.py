"""
Preflight checks for the BTC paper-trading bot.

Usage:
    python preflight_v12.py
        Read-only checks. Places no orders.

    python preflight_v12.py --order-test
        Buys and sells a small amount of BTC on the Alpaca PAPER account.

    python preflight_v12.py --order-test --notional 20
        Explicitly sets the test order size.

IMPORTANT:
    - This script uses PAPER trading only.
    - The order test can leave a position open if the broker or API becomes
      unavailable. Always verify the Alpaca dashboard after a failed test.
    - Each order test uses a unique state directory.
    - The test never touches the production bot ledger.
"""

import argparse
import json
import math
import os
import sys
import time
from collections import namedtuple
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import v12_validation as V
from v8_execution import BrokerError, ExecConfig, ExecutionManager


Check = namedtuple("Check", "name status detail")

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"

TAGS = {
    PASS: "[ OK ]",
    WARN: "[WARN]",
    FAIL: "[FAIL]",
}

MAX_TEST_NOTIONAL = 50.0
DATA_MAX_AGE_HOURS = 3.0
EDGE_MAX_AGE_DAYS = 14
ORDER_TIMEOUT_SECONDS = 90
CLEANUP_TIMEOUT_SECONDS = 60


def utc_now():
    return datetime.now(timezone.utc)


def as_utc_timestamp(value):
    """
    Convert a datetime-like value to a timezone-aware UTC Timestamp.

    Returns None when the value is invalid.
    """
    try:
        ts = pd.Timestamp(value)

        if pd.isna(ts):
            return None

        if ts.tzinfo is None:
            return None

        return ts.tz_convert("UTC")

    except (TypeError, ValueError, OverflowError):
        return None


def safe_float(value, default=None):
    try:
        result = float(value)
        if not math.isfinite(result):
            return default
        return result
    except (TypeError, ValueError):
        return default


def account_position_value(position):
    if position is None:
        return 0.0

    qty = safe_float(getattr(position, "qty", None), 0.0)
    price = safe_float(getattr(position, "current_price", None), 0.0)

    return abs(qty * price)


def get_broker_position(broker):
    """
    Return the BTC position, or None when flat.
    """
    return broker.get_position()


def get_broker_open_orders(broker):
    orders = broker.get_open_orders()
    return list(orders) if orders else []


def check_result(name, status, detail):
    return Check(name, status, detail)


def check_account(broker):
    try:
        account = broker.get_account()

    except BrokerError as exc:
        return Check(
            "Paper account reachable",
            FAIL,
            f"{exc} (check credentials and PAPER account configuration)",
        )

    except Exception as exc:
        return Check(
            "Paper account reachable",
            FAIL,
            f"Unexpected account error: {exc}",
        )

    if not getattr(account, "active", False):
        return Check(
            "Paper account reachable",
            FAIL,
            "Account is not ACTIVE",
        )

    equity = safe_float(getattr(account, "equity", None))
    cash = safe_float(getattr(account, "cash", None))

    if equity is None or cash is None:
        return Check(
            "Paper account reachable",
            WARN,
            "Account is reachable, but equity or cash could not be read",
        )

    return Check(
        "Paper account reachable",
        PASS,
        f"equity ${equity:,.2f}, cash ${cash:,.2f}",
    )


def check_asset(trading_client, symbol="BTC/USD"):
    try:
        asset = trading_client.get_asset(symbol)

    except Exception as exc:
        return Check(
            "BTC/USD tradable",
            FAIL,
            f"Could not retrieve asset details: {exc}",
        )

    tradable = getattr(asset, "tradable", None)
    fractionable = getattr(asset, "fractionable", None)
    min_order = getattr(asset, "min_order_size", None)
    increment = getattr(asset, "min_trade_increment", None)

    detail = (
        f"tradable={tradable}, "
        f"fractionable={fractionable}, "
        f"min order={min_order}, "
        f"min increment={increment}"
    )

    if tradable is False:
        return Check("BTC/USD tradable", FAIL, detail)

    if tradable is not True:
        return Check(
            "BTC/USD tradable",
            WARN,
            detail + " (tradability could not be confirmed)",
        )

    return Check("BTC/USD tradable", PASS, detail)


def check_flat(broker):
    try:
        position = get_broker_position(broker)
        orders = get_broker_open_orders(broker)

    except BrokerError as exc:
        return Check("Account is flat", FAIL, str(exc))

    except Exception as exc:
        return Check("Account is flat", FAIL, f"Unexpected error: {exc}")

    problems = []

    if position is not None:
        value = account_position_value(position)

        if value >= 1.0:
            qty = safe_float(getattr(position, "qty", None), 0.0)
            problems.append(
                f"existing BTC position: {qty:.8f} BTC (~${value:,.2f})"
            )

    if orders:
        problems.append(f"{len(orders)} open BTC order(s)")

    if problems:
        return Check(
            "Account is flat",
            WARN,
            "; ".join(problems)
            + ". Close or reconcile these before running the order test.",
        )

    return Check(
        "Account is flat",
        PASS,
        "No meaningful BTC position and no open BTC orders",
    )


def check_data(data):
    try:
        latest = data.latest_bar_time()
        hist = data.history()

    except Exception as exc:
        return Check("Market data", FAIL, str(exc))

    if latest is None or hist is None or len(hist) == 0:
        return Check("Market data", FAIL, "No market bars returned")

    latest_ts = as_utc_timestamp(latest)

    if latest_ts is None:
        return Check(
            "Market data",
            FAIL,
            "Latest bar timestamp is invalid or timezone-naive",
        )

    now = pd.Timestamp.now(tz="UTC")
    age_h = (now - latest_ts).total_seconds() / 3600

    if age_h < -0.1:
        return Check(
            "Market data",
            FAIL,
            f"Latest bar is {-age_h:.2f} hours in the future. Check clock/timezone.",
        )

    if "volume" not in hist.columns:
        return Check(
            "Market data",
            FAIL,
            "Historical data does not contain a volume column",
        )

    zero_volume = int((hist["volume"] == 0).sum())

    missing_hours = None

    if isinstance(hist.index, pd.DatetimeIndex):
        try:
            idx = pd.DatetimeIndex(hist.index)

            if idx.tz is None:
                return Check(
                    "Market data",
                    FAIL,
                    "Historical index is timezone-naive",
                )

            idx = idx.tz_convert("UTC").sort_values()
            idx = idx[~idx.duplicated()]

            if len(idx) >= 2:
                expected = pd.date_range(
                    start=idx[0],
                    end=idx[-1],
                    freq="1h",
                )

                missing_hours = len(expected.difference(idx))

        except Exception:
            missing_hours = None

    detail = (
        f"{len(hist)} hourly bars, "
        f"latest {latest_ts:%Y-%m-%d %H:%M} UTC "
        f"({age_h:.2f} h ago), "
        f"{zero_volume} zero-volume bars"
    )

    if missing_hours is not None:
        detail += f", {missing_hours} missing hourly timestamps"

    if age_h > DATA_MAX_AGE_HOURS:
        return Check(
            "Market data",
            WARN,
            detail + ". Data appears stale.",
        )

    if missing_hours is not None and missing_hours > 0:
        return Check(
            "Market data",
            WARN,
            detail + ". Missing timestamps may affect the 3-hour target.",
        )

    return Check("Market data", PASS, detail)


def check_edge_report(base):
    path = Path(base) / "edge_report_v12.json"

    if not path.exists():
        return Check(
            "Edge report",
            WARN,
            "No edge_report_v12.json found. Run research_v12.py. "
            "The bot will not trade without a valid report.",
        )

    try:
        report = json.loads(path.read_text(encoding="utf-8"))

    except json.JSONDecodeError as exc:
        return Check(
            "Edge report",
            FAIL,
            f"Invalid JSON: {exc}",
        )

    except OSError as exc:
        return Check(
            "Edge report",
            FAIL,
            f"Could not read report: {exc}",
        )

    if not isinstance(report, dict):
        return Check(
            "Edge report",
            FAIL,
            "Report root must be a JSON object",
        )

    generated = report.get("generated_utc")

    if not generated:
        return Check(
            "Edge report",
            FAIL,
            "Missing generated_utc timestamp",
        )

    generated_ts = as_utc_timestamp(generated)

    if generated_ts is None:
        return Check(
            "Edge report",
            FAIL,
            "generated_utc is invalid or has no timezone",
        )

    age_seconds = (
        pd.Timestamp.now(tz="UTC") - generated_ts
    ).total_seconds()

    if age_seconds < -300:
        return Check(
            "Edge report",
            FAIL,
            "Report timestamp is more than five minutes in the future",
        )

    age_days = max(0.0, age_seconds / 86400)

    problems = []

    if report.get("source") not in ("alpaca", "csv"):
        problems.append("source is not recognized")

    if report.get("config_hash") != V.model_config_hash():
        problems.append("model/config hash does not match")

    if age_days > EDGE_MAX_AGE_DAYS:
        problems.append(f"report is {age_days:.1f} days old")

    verdict = report.get("verdict")

    if verdict not in ("EDGE_LIKELY", "INCONCLUSIVE", "NO_EDGE"):
        problems.append(f"unknown verdict: {verdict!r}")

    detail = f"verdict={verdict}, age={age_days:.1f} days"

    if problems:
        return Check(
            "Edge report",
            WARN,
            detail + ". Bot should reject this report: " + "; ".join(problems),
        )

    if verdict != "EDGE_LIKELY":
        return Check(
            "Edge report",
            PASS,
            detail + ". No orders permitted by the edge gate.",
        )

    return Check(
        "Edge report",
        PASS,
        detail + ". Edge gate permits trading.",
    )


def check_files(base):
    base = Path(base)
    probe = base / ".preflight_write_test"

    try:
        base.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()

    except OSError as exc:
        try:
            if probe.exists():
                probe.unlink()
        except OSError:
            pass

        return Check(
            "Can write files here",
            FAIL,
            str(exc),
        )

    return Check(
        "Can write files here",
        PASS,
        str(base.resolve()),
    )


def _wait(
    manager,
    clock=time.time,
    sleep=time.sleep,
    timeout=ORDER_TIMEOUT_SECONDS,
):
    """
    Reconcile until no unresolved orders remain.

    Returns False on timeout or reconciliation failure.
    """
    start = clock()

    while clock() - start < timeout:
        try:
            manager.reconcile()

            if not manager.has_unresolved():
                return True

        except Exception:
            return False

        sleep(2)

    return False


def _verify_flat(broker, manager):
    """
    Confirm both the internal ledger and broker are flat.
    """
    try:
        position = broker.get_position()
        orders = get_broker_open_orders(broker)

        ledger_qty = safe_float(
            manager.ledger.get("qty"),
            0.0,
        )

        broker_qty = (
            safe_float(getattr(position, "qty", None), 0.0)
            if position is not None
            else 0.0
        )

        flat = (
            abs(ledger_qty) <= 1e-9
            and abs(broker_qty) <= 1e-9
            and len(orders) == 0
            and not manager.has_unresolved()
        )

        return flat, ledger_qty, broker_qty, len(orders)

    except Exception:
        return False, None, None, None


def _cleanup_test_position(
    broker,
    manager,
    clock,
    sleep,
):
    """
    Attempt to close a position created by this test.

    Never submit another exit while an order remains unresolved.
    This is a best-effort safety mechanism, not a guarantee that
    the broker will accept or fill the cleanup order.
    """
    try:
        manager.reconcile()

    except Exception as exc:
        return (
            WARN,
            f"Could not reconcile during cleanup: {exc}. "
            "Check the Alpaca dashboard manually.",
        )

    if manager.has_unresolved():
        resolved = _wait(
            manager,
            clock,
            sleep,
            timeout=CLEANUP_TIMEOUT_SECONDS,
        )

        if not resolved:
            return (
                WARN,
                "An order remains unresolved. No additional exit was submitted. "
                "Check the Alpaca dashboard.",
            )

    try:
        position = broker.get_position()

    except Exception as exc:
        return (
            WARN,
            f"Could not inspect broker position during cleanup: {exc}",
        )

    if position is None:
        return PASS, "No broker position remains"

    qty = safe_float(getattr(position, "qty", None), 0.0)

    if abs(qty) <= 1e-9:
        return PASS, "Broker position is effectively zero"

    try:
        manager.reconcile()

        if manager.has_unresolved():
            return (
                WARN,
                "An order became unresolved before cleanup. "
                "Manual verification required.",
            )

        manager.flatten_if_safe("preflight_cleanup")

        if not _wait(
            manager,
            clock,
            sleep,
            timeout=CLEANUP_TIMEOUT_SECONDS,
        ):
            return (
                WARN,
                "Cleanup order did not resolve within the timeout. "
                "Check the Alpaca dashboard immediately.",
            )

        flat, ledger_qty, broker_qty, open_orders = _verify_flat(
            broker,
            manager,
        )

        if flat:
            return PASS, "Cleanup completed. Broker and ledger are flat."

        return (
            WARN,
            "Cleanup attempted, but flat state could not be confirmed. "
            f"ledger={ledger_qty}, broker={broker_qty}, "
            f"open_orders={open_orders}. Verify manually.",
        )

    except Exception as exc:
        return (
            WARN,
            f"Cleanup failed: {exc}. Verify the Alpaca dashboard manually.",
        )


def order_test(
    broker,
    base,
    notional,
    clock=time.time,
    sleep=time.sleep,
    data=None,
):
    """
    Execute a small PAPER buy/sell round trip.

    Uses an isolated, unique state folder.

    Attempts cleanup on every unsuccessful exit path.
    """
    checks = []

    run_id = utc_now().strftime("%Y%m%dT%H%M%S_%fZ")
    work = Path(base) / "preflight_runs" / run_id

    try:
        work.mkdir(parents=True, exist_ok=False)

    except OSError as exc:
        return [
            Check(
                "Order test",
                FAIL,
                f"Could not create isolated test directory: {exc}",
            )
        ]

    state_path = work / "state.json"
    state = {}

    def save():
        state_path.write_text(
            json.dumps(state, indent=2),
            encoding="utf-8",
        )

    def make_manager(current_state):
        return ExecutionManager(
            broker,
            current_state,
            save,
            ExecConfig(
                fee_rate=V.FEE_RATE,
                slippage_rate=V.SLIPPAGE_RATE,
            ),
            clock,
            fills_file=str(work / "fills.csv"),
            trades_file=str(work / "trades.csv"),
        )

    manager = make_manager(state)

    test_started = False
    completed = False

    def fail(name, detail):
        checks.append(Check(name, FAIL, detail))

    try:
        account_before = broker.get_account()

        equity_before = safe_float(
            getattr(account_before, "equity", None)
        )

        manager.reconcile()

        if manager.has_unresolved():
            fail(
                "Order test: initial state",
                "Existing unresolved orders were found.",
            )
            return checks

        position = broker.get_position()

        if position is not None and account_position_value(position) >= 1.0:
            fail(
                "Order test: initial state",
                "Account is not flat. Refusing to submit a test order.",
            )
            return checks

        if get_broker_open_orders(broker):
            fail(
                "Order test: initial state",
                "Open BTC orders exist. Refusing to submit a test order.",
            )
            return checks

        test_started = True

        client_id = manager.submit_entry(
            notional,
            "preflight",
            "preflight",
        )

        if client_id is None:
            fail(
                "Order test: buy",
                "Entry was refused by the execution manager.",
            )
            return checks

        if not _wait(manager, clock, sleep):
            fail(
                "Order test: buy",
                "Order did not resolve within the timeout. "
                "Check the Alpaca dashboard.",
            )
            return checks

        record = manager.orders.get(client_id)

        if record is None:
            fail(
                "Order test: buy",
                "Order was not found in the execution manager.",
            )
            return checks

        filled_qty = safe_float(
            manager.ledger.get("qty"),
            0.0,
        )

        avg_cost = safe_float(
            manager.ledger.get("avg_cost"),
            0.0,
        )

        if record.get("final_status") != "filled" or filled_qty <= 0:
            fail(
                "Order test: buy",
                f"Unexpected status={record.get('final_status')}, "
                f"filled_qty={record.get('filled_qty')}",
            )
            return checks

        if avg_cost <= 0:
            fail(
                "Order test: buy",
                "Entry filled, but the ledger has no valid average cost.",
            )
            return checks

        detail = (
            f"filled {filled_qty:.8f} BTC "
            f"at ${avg_cost:,.2f} "
            f"(client id {client_id[:18]}...)"
        )

        if data is not None:
            try:
                last = safe_float(
                    data.history()["close"].iloc[-1]
                )

                if last and last > 0:
                    difference = (avg_cost / last - 1) * 100
                    detail += f", {difference:+.3f}% vs last bar close"

            except Exception:
                detail += ", last-bar comparison unavailable"

        checks.append(Check("Order test: buy", PASS, detail))

        position = broker.get_position()

        broker_qty = (
            safe_float(getattr(position, "qty", None), 0.0)
            if position is not None
            else 0.0
        )

        difference_usd = abs(broker_qty - filled_qty) * avg_cost

        if difference_usd > 1.0:
            fail(
                "Order test: ledger matches broker",
                f"Broker={broker_qty:.8f} BTC, "
                f"ledger={filled_qty:.8f} BTC, "
                f"difference=${difference_usd:.2f}",
            )
            return checks

        checks.append(
            Check(
                "Order test: ledger matches broker",
                PASS,
                f"broker={broker_qty:.8f} BTC, "
                f"ledger={filled_qty:.8f} BTC",
            )
        )

        disk_state = json.loads(
            state_path.read_text(encoding="utf-8")
        )

        manager = make_manager(disk_state)
        state = manager.state

        manager.reconcile()

        recovered_qty = safe_float(
            manager.ledger.get("qty"),
            0.0,
        )

        if (
            abs(recovered_qty - filled_qty) > 1e-9
            or manager.has_unresolved()
        ):
            fail(
                "Order test: restart recovery",
                f"Recovered qty={recovered_qty:.8f}, "
                f"expected={filled_qty:.8f}, "
                f"unresolved={manager.has_unresolved()}",
            )
            return checks

        checks.append(
            Check(
                "Order test: restart recovery",
                PASS,
                "State rebuilt from disk and reconciled without duplication.",
            )
        )

        exit_qty = safe_float(
            manager.ledger.get("qty"),
            0.0,
        )

        if exit_qty <= 0:
            fail(
                "Order test: sell",
                "Ledger contains no BTC to sell.",
            )
            return checks

        exit_client_id = manager.submit_exit(
            exit_qty,
            "preflight",
        )

        if exit_client_id is None:
            fail(
                "Order test: sell",
                "Exit was refused by the execution manager.",
            )
            return checks

        if not _wait(manager, clock, sleep):
            fail(
                "Order test: sell",
                "Exit order did not resolve within the timeout. "
                "Check the Alpaca dashboard.",
            )
            return checks

        exit_record = manager.orders.get(exit_client_id)

        if exit_record is None:
            fail(
                "Order test: sell",
                "Exit order was not found in the execution manager.",
            )
            return checks

        if exit_record.get("final_status") != "filled":
            fail(
                "Order test: sell",
                f"Exit ended with status "
                f"{exit_record.get('final_status')}.",
            )
            return checks

        sleep(3)

        flat, ledger_qty, broker_qty, open_orders = _verify_flat(
            broker,
            manager,
        )

        if not flat:
            fail(
                "Order test: sell",
                "Flat state not confirmed. "
                f"ledger={ledger_qty}, broker={broker_qty}, "
                f"open_orders={open_orders}.",
            )
            return checks

        exit_price = safe_float(
            exit_record.get("avg_fill_price")
        )

        exit_filled_qty = safe_float(
            exit_record.get("filled_qty")
        )

        checks.append(
            Check(
                "Order test: sell",
                PASS,
                f"sold {exit_filled_qty or 0:.8f} BTC "
                f"at ${exit_price or 0:,.2f}; "
                "broker and ledger confirmed flat",
            )
        )

        if exit_price is not None and exit_price > 0:
            price_difference_pct = (
                (avg_cost - exit_price) / avg_cost
            ) * 100

            checks.append(
                Check(
                    "Order test: execution price movement",
                    WARN,
                    f"Entry average=${avg_cost:,.2f}, "
                    f"exit average=${exit_price:,.2f}, "
                    f"price difference={price_difference_pct:+.3f}%. "
                    "This includes BTC price movement and execution effects; "
                    "it is NOT an exact fee measurement.",
                )
            )
        else:
            checks.append(
                Check(
                    "Order test: execution price movement",
                    WARN,
                    "Could not read the exit average fill price.",
                )
            )

        try:
            sleep(3)

            account_after = broker.get_account()

            equity_after = safe_float(
                getattr(account_after, "equity", None)
            )

            if equity_before is not None and equity_after is not None:
                delta = equity_after - equity_before

                checks.append(
                    Check(
                        "Order test: account equity diagnostic",
                        WARN,
                        f"Equity changed by ${delta:+.4f}. "
                        "This is not an exact transaction-cost figure: "
                        "market movement and valuation timing also affect it.",
                    )
                )

            else:
                checks.append(
                    Check(
                        "Order test: account equity diagnostic",
                        WARN,
                        "Could not compare account equity snapshots.",
                    )
                )

        except Exception as exc:
            checks.append(
                Check(
                    "Order test: account equity diagnostic",
                    WARN,
                    f"Could not retrieve final equity: {exc}",
                )
            )

        checks.append(
            Check(
                "Order test: fee verification",
                WARN,
                "Exact fees have not been independently verified. "
                "Inspect broker execution records and actual fee fields "
                "before changing research cost assumptions.",
            )
        )

        completed = True

    except Exception as exc:
        fail(
            "Order test",
            f"Unexpected error: {type(exc).__name__}: {exc}",
        )

    finally:
        if test_started and not completed:
            status, detail = _cleanup_test_position(
                broker,
                manager,
                clock,
                sleep,
            )

            checks.append(
                Check(
                    "Order test: cleanup",
                    status,
                    detail,
                )
            )

        elif completed:
            flat, ledger_qty, broker_qty, open_orders = _verify_flat(
                broker,
                manager,
            )

            if not flat:
                status, detail = _cleanup_test_position(
                    broker,
                    manager,
                    clock,
                    sleep,
                )

                checks.append(
                    Check(
                        "Order test: final cleanup",
                        status,
                        detail,
                    )
                )

    return checks


def run_preflight(
    broker,
    data,
    trading_client,
    base=".",
    order_notional=None,
    clock=time.time,
    sleep=time.sleep,
    emit=print,
):
    checks = []

    def add(check):
        checks.append(check)

        emit(
            f"{TAGS[check.status]} "
            f"{check.name}: {check.detail}"
        )

        return check

    add(check_files(base))

    account = add(check_account(broker))

    if account.status == FAIL:
        return checks

    add(check_asset(trading_client))

    flat = add(check_flat(broker))

    add(check_data(data))

    add(check_edge_report(base))

    if order_notional is not None:
        if flat.status != PASS:
            add(
                Check(
                    "Order test",
                    FAIL,
                    "Skipped because the account is not confirmed flat.",
                )
            )

        else:
            emit(
                "\nStarting a small PAPER order round trip. "
                "This will submit real paper orders."
            )

            results = order_test(
                broker,
                base,
                order_notional,
                clock,
                sleep,
                data,
            )

            for result in results:
                add(result)

    return checks


def validate_args(args, parser):
    if args.order_test:
        if not math.isfinite(args.notional) or args.notional <= 0:
            parser.error("--notional must be a finite positive number")

        if args.notional > MAX_TEST_NOTIONAL:
            parser.error(
                f"--notional cannot exceed ${MAX_TEST_NOTIONAL:.2f}"
            )

    return args


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--order-test",
        action="store_true",
        help="buy and sell a small amount on the PAPER account",
    )

    parser.add_argument(
        "--notional",
        type=float,
        default=20.0,
        help="test order size in USD (default 20, maximum 50)",
    )

    parser.add_argument(
        "--dir",
        default=".",
        help="bot working directory",
    )

    args = validate_args(parser.parse_args(argv), parser)

    base = Path(args.dir)

    key = os.environ.get("ALPACA_KEY")
    secret = os.environ.get("ALPACA_SECRET")

    if not key or not secret:
        print(
            "[FAIL] ALPACA_KEY / ALPACA_SECRET are not set. "
            "Use your PAPER credentials."
        )

        print(
            'PowerShell: $env:ALPACA_KEY="..."; '
            '$env:ALPACA_SECRET="..."'
        )

        print(
            "cmd.exe: set ALPACA_KEY=... "
            "and set ALPACA_SECRET=..."
        )

        return 1

    try:
        from alpaca.trading.client import TradingClient
        from v8_data import AlpacaData
        from v8_execution import AlpacaBroker

    except ImportError as exc:
        print(f"[FAIL] Required dependency/module unavailable: {exc}")
        return 1

    try:
        # Explicitly PAPER. There is no live-trading option here.
        trading = TradingClient(
            key,
            secret,
            paper=True,
        )

        broker = AlpacaBroker(trading)
        data = AlpacaData(days=30)

    except Exception as exc:
        print(f"[FAIL] Could not initialize Alpaca clients: {exc}")
        return 1

    checks = run_preflight(
        broker=broker,
        data=data,
        trading_client=trading,
        base=base,
        order_notional=args.notional if args.order_test else None,
    )

    failures = [
        check for check in checks
        if check.status == FAIL
    ]

    warnings = [
        check for check in checks
        if check.status == WARN
    ]

    print()

    if failures:
        print(
            f"{len(failures)} check(s) FAILED. "
            "Do not start the bot until these are resolved."
        )

        if args.order_test:
            print(
                "Verify the Alpaca dashboard, especially if the order "
                "test reported an unresolved order or cleanup warning."
            )

        return 1

    if warnings:
        print(
            f"All blocking checks passed, "
            f"but there are {len(warnings)} warning(s)."
        )

    else:
        print("All checks passed.")

    if not args.order_test:
        print(
            "Run with --order-test to verify the PAPER execution path."
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
