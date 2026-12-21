"""
V8 paper-trading bot.

What changed in philosophy: the bot only opens positions when research_v12.py has
produced a FRESH edge report whose verdict is EDGE_LIKELY. Otherwise it still runs,
reconciles, and logs every prediction (so forward evidence accumulates), but it does
not trade. ENTRY_POLICY = "paper_explore" overrides that gate for plumbing tests on
a paper account, and every such trade is tagged "explore".

PAPER ONLY. There is deliberately no live-mode switch in this file.

Files in the working folder
    bot_state.json   persistent state (orders, ledger, halts, baselines)
    status.json      heartbeat, rewritten every loop
    predictions.csv  every prediction + what happened 3 hours later
    fills.csv        every fill, as reported by the broker
    trades.csv       every exit fill with estimated costs
    edge_report_v12.json written by research_v12.py
    STOP             create to halt + flatten, delete to resume
    RESET_HALT       create to clear a max-drawdown halt
    ADOPT_POSITION   create to make the ledger adopt a position the broker holds
"""
import json
import logging
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import v12_validation as V
from v8_execution import (
    AlpacaBroker, BrokerError, ExecConfig, ExecutionManager, _append_row, _file_has_key,
)

log = logging.getLogger("BTCBot")


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class BotConfig:
    trade_usd: float = 100.0
    max_position_usd: float = 100.0
    min_order_usd: float = 1.0

    # risk limits
    max_daily_loss_usd: float = 10.0          # halts until the next UTC day
    max_total_drawdown_usd: float = 50.0      # halts until a human creates RESET_HALT
    max_position_loss_usd: float = 5.0        # disaster stop, estimated net of costs
    hold_hours: int = V.PREDICTION_HORIZON    # the horizon the model was validated on

    max_buys_per_day: int = 4
    buy_cooldown_seconds: float = 3600
    stopout_cooldown_seconds: float = 4 * 3600
    check_every: float = 300

    # entry gating
    entry_policy: str = "validated_only"      # or "paper_explore" (plumbing tests only)
    explore_edge: float = 0.08
    max_report_age_days: float = 14

    error_halt_after: int = 20
    loop_gap_warn_seconds: float = 900     # warn if the loop was away this long (PC asleep?)


class Paths:
    def __init__(self, base="."):
        self.base = Path(base)

    def __getattr__(self, name):
        files = {
            "state": "bot_state.json", "status": "status.json",
            "predictions": "predictions.csv", "fills": "fills.csv", "trades": "trades.csv",
            "edge_report": "edge_report_v12.json", "kill": "STOP", "reset": "RESET_HALT",
            "adopt": "ADOPT_POSITION", "reports": "daily_reports",
        }
        if name in files:
            return self.base / files[name]
        raise AttributeError(name)


PREDICTION_HEADER = [
    "bar_time", "probability", "base_rate", "trend_up", "rsi", "atr_pct",
    "signal_close", "entry_open", "exit_open", "future_return", "exceeded_cost",
]


# ============================================================
# WINDOWS-SAFE FILE HELPERS
# ============================================================

def replace_with_retry(tmp, dest, attempts=8, delay=0.25, sleep=time.sleep):
    """
    Windows refuses to replace a file while another program has it open (a report being read,
    antivirus, OneDrive). Retry for a couple of seconds before giving up.
    """
    for attempt in range(attempts):
        try:
            tmp.replace(dest)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            sleep(delay)


class SingleInstance:
    """
    Refuses a second bot in the same folder: two bots on one account would fight over orders.
    Uses a local port derived from the folder path. The OS frees it the moment the process dies,
    so there is no stale lock file to clean up after a crash.
    """

    def __init__(self, folder):
        import zlib

        key = str(Path(folder).resolve()).lower().encode()
        self.port = 20000 + zlib.crc32(key) % 20000
        self.sock = None

    def acquire(self):
        import socket

        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):          # Windows
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            s.bind(("127.0.0.1", self.port))
        except OSError:
            s.close()
            return False

        self.sock = s
        return True

    def release(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None


# ============================================================
# STATE STORE
# ============================================================

class StateStore:
    def __init__(self, path):
        self.path = Path(path)
        self.state = {}

    def load(self):
        if self.path.exists():
            try:
                self.state = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                raise RuntimeError("State file is corrupted. Refusing to trade.") from exc
        return self.state

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        replace_with_retry(tmp, self.path)


def _jsonable(obj):
    return json.loads(json.dumps(obj, default=str))


# ============================================================
# THE BOT
# ============================================================

class Bot:
    def __init__(self, broker, data, paths=None, cfg=None, clock=time.time):
        self.broker = broker
        self.data = data
        self.paths = paths or Paths()
        self.cfg = cfg or BotConfig()
        self.clock = clock

        self.store = StateStore(self.paths.state)
        self.state = self.store.load()
        self.state.setdefault("halts", {})

        self.mgr = ExecutionManager(
            broker, self.state, self.store.save,
            ExecConfig(fee_rate=V.FEE_RATE, slippage_rate=V.SLIPPAGE_RATE),
            clock,
            fills_file=str(self.paths.fills),
            trades_file=str(self.paths.trades),
        )

        self.status = {}
        self.consecutive_errors = 0
        self.last_delay = self.cfg.check_every

    # ---------- small helpers ----------

    def now(self):
        return self.clock()

    def utc_date(self):
        return datetime.fromtimestamp(self.now(), tz=timezone.utc).date().isoformat()

    def save(self):
        self.store.save()

    @property
    def halts(self):
        return self.state["halts"]

    def halt(self, name, **info):
        if name not in self.halts:
            self.halts[name] = {"since": datetime.fromtimestamp(self.now(), tz=timezone.utc).isoformat(), **info}
            self.save()
            log.critical("HALT: %s %s", name, info)

    def clear_halt(self, name, why):
        if name in self.halts:
            del self.halts[name]
            self.save()
            log.warning("Halt cleared: %s (%s)", name, why)

    # ---------- operator commands (files) ----------

    def process_commands(self, equity):
        # STOP: halts while the file exists; deleting it clears ONLY the kill-switch halt.
        if self.paths.kill.exists():
            self.halt("kill_switch")
        else:
            self.clear_halt("kill_switch", "STOP file removed")

        # RESET_HALT: the deliberate manual reset for a max-drawdown halt.
        if self.paths.reset.exists():
            if "max_total_drawdown" in self.halts:
                self.state["high_water_equity"] = equity
                self.clear_halt("max_total_drawdown", "RESET_HALT file")
            else:
                log.info("RESET_HALT file ignored: no drawdown halt is active")
            self._unlink(self.paths.reset)

        # ADOPT_POSITION: the ledger takes over whatever the broker holds.
        if self.paths.adopt.exists():
            if self.mgr.flags["position_mismatch"]:
                self.mgr.adopt_broker_position()
            else:
                log.info("ADOPT_POSITION file ignored: no mismatch to resolve")
            self._unlink(self.paths.adopt)

    @staticmethod
    def _unlink(path):
        try:
            path.unlink()
        except OSError:
            log.exception("Could not delete %s", path)

    # ---------- risk ----------

    def update_risk(self, equity):
        today = self.utc_date()

        if self.state.get("baseline_date") != today:
            previous = self.state.get("baseline_date")

            if previous:
                log.info("Day %s ended: equity change %.2f", previous,
                         equity - float(self.state["baseline_equity"]))
                self.write_daily_report(previous)

            self.state["baseline_date"] = today
            self.state["baseline_equity"] = equity
            self.state["buys_today"] = 0
            self.clear_halt("daily_loss", "new UTC day")
            self.save()

        if self.state.get("high_water_equity") is None:
            self.state["high_water_equity"] = equity

        self.state["high_water_equity"] = max(float(self.state["high_water_equity"]), equity)

        drawdown = float(self.state["high_water_equity"]) - equity
        daily_loss = float(self.state["baseline_equity"]) - equity

        self.status["drawdown_usd"] = round(drawdown, 2)
        self.status["daily_loss_usd"] = round(daily_loss, 2)

        if drawdown >= self.cfg.max_total_drawdown_usd:
            self.halt("max_total_drawdown", drawdown=round(drawdown, 2))

        if daily_loss >= self.cfg.max_daily_loss_usd:
            self.halt("daily_loss", loss=round(daily_loss, 2))

    def write_daily_report(self, day):
        try:
            import report_v12

            text = report_v12.build_report(self.paths.base)
            self.paths.reports.mkdir(parents=True, exist_ok=True)
            (self.paths.reports / f"{day}.txt").write_text(text, encoding="utf-8")
        except Exception:
            log.exception("Could not write daily report")

    # ---------- edge gating ----------

    def load_edge_report(self):
        try:
            return json.loads(self.paths.edge_report.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def entry_decision(self):
        """Returns (allowed, edge, tag, note)."""
        explore = self.cfg.entry_policy == "paper_explore"
        report = self.load_edge_report()

        def blocked(note):
            if explore:
                return True, self.cfg.explore_edge, "explore", f"UNVALIDATED: {note}"
            return False, None, None, note

        if report is None:
            return blocked("no edge_report_v12.json (run research_v12.py)")

        # CSV input is useful for research, but its provenance cannot be verified by
        # this process. Only reports downloaded directly from Alpaca may unlock entries.
        if report.get("source") != "alpaca":
            return blocked("edge report requires real market data generated directly from Alpaca")

        if report.get("config_hash") != V.model_config_hash():
            return blocked("edge report was made for a different model/config")

        try:
            generated = pd.Timestamp(report["generated_utc"])
            if generated.tzinfo is None:
                return blocked("edge report timestamp must include a timezone")
            age_days = (self.now() - generated.tz_convert("UTC").timestamp()) / 86400
        except (KeyError, TypeError, ValueError):
            return blocked("edge report has no valid timestamp")

        if age_days < -5 / 1440:
            return blocked("edge report timestamp is in the future")
        if age_days > self.cfg.max_report_age_days:
            return blocked(f"edge report is {age_days:.0f} days old")

        verdict = report.get("verdict")

        if verdict != "EDGE_LIKELY" or report.get("buy_edge") is None:
            return blocked(f"verdict is {verdict}")

        try:
            edge = float(report["buy_edge"])
        except (TypeError, ValueError):
            return blocked("edge threshold is invalid")
        if not math.isfinite(edge) or not 0 <= edge <= 0.95:
            return blocked("edge threshold is outside the valid range")

        return True, edge, "validated", "validated edge"

    # ---------- the loop body ----------

    def step(self):
        try:
            self._step()
        finally:
            try:
                self.mgr.flush_outbox()
            except Exception:
                log.exception("Could not flush journal rows")

    def _step(self):
        for key in ("blocked", "flatten", "position", "last_signal"):
            self.status.pop(key, None)

        account = self.broker.get_account()

        if not account.active:
            self.status["blocked"] = "account_inactive"
            return

        equity = account.equity
        self.status["equity"] = round(equity, 2)

        # 1. Truth first: what does the broker say about our orders and position?
        self.mgr.reconcile()

        # 2. Operator commands and risk limits.
        self.process_commands(equity)
        self.update_risk(equity)

        self.status["halts"] = list(self.halts)

        # 3. Any halt: no entries, cancel entry orders, flatten when safe.
        #    Predictions are still logged: forward evidence must not have holes.
        if self.halts:
            self.mgr.cancel_open_entries()
            self.status["flatten"] = self.mgr.flatten_if_safe(next(iter(self.halts)))
            self.log_predictions_only()
            return

        # 4. Anything unresolved or inconsistent blocks trading (but is still reported).
        if not self.mgr.entries_allowed():
            self.status["blocked"] = self.describe_blocks()
            self.log_predictions_only()
            return

        # 5. Manage an open position (time exit + disaster stop).
        exited = self.manage_position()

        # 6. Once per completed hourly bar: predict, log, and maybe enter.
        self.process_new_bar(allow_entry=not exited)

    def log_predictions_only(self):
        try:
            self.process_new_bar(allow_entry=False)
        except Exception:
            log.exception("Could not log prediction while trading is blocked")

    def describe_blocks(self):
        f = self.mgr.flags
        reasons = []

        if self.mgr.has_unresolved():
            reasons.append("unresolved_order")
        if f["untracked_orders"]:
            reasons.append("untracked_open_order")
        if f["position_mismatch"]:
            reasons.append("position_mismatch (create ADOPT_POSITION to accept the broker's position)")
        if f["uncertain_orders"] or f["broker_uncertain"]:
            reasons.append("broker_uncertain")
        if f["position_uncertain"]:
            reasons.append("position_uncertain")

        return reasons

    def manage_position(self):
        """Returns True if an exit was submitted."""
        try:
            view = self.mgr.position_view()
        except BrokerError:
            self.status["blocked"] = ["position_uncertain"]
            return True

        if view is None:
            return False

        cfg = self.cfg
        qty, cost, price = view["qty"], view["avg_cost"], view["price"]

        costs = (V.FEE_RATE + V.SLIPPAGE_RATE) * (cost + price) * qty
        est_net = (price - cost) * qty - costs

        held_hours = (self.now() - float(view["entry_time"])) / 3600 if view["entry_time"] else None

        self.status["position"] = {
            "qty": qty, "avg_cost": round(cost, 2), "price": round(price, 2),
            "est_net_pnl": round(est_net, 2),
            "held_hours": round(held_hours, 2) if held_hours is not None else None,
            "tag": view["tag"],
        }

        reason = None

        if est_net <= -cfg.max_position_loss_usd:
            reason = "position_stop"
            self.state["no_buy_until"] = self.now() + cfg.stopout_cooldown_seconds
            self.save()
        elif held_hours is None:
            reason = "missing_entry_time"
        elif held_hours >= cfg.hold_hours:
            reason = "time_exit"

        if reason is None:
            return False

        log.warning("EXIT: %s (est_net=%.2f held=%s h)", reason, est_net, held_hours)
        self.mgr.submit_exit(qty, reason)
        return True

    # ---------- prediction handling ----------

    def process_new_bar(self, allow_entry=True):
        latest = self.data.latest_bar_time()

        if latest is None:
            return

        bar_id = pd.Timestamp(latest).isoformat()

        if self.state.get("last_processed_bar") == bar_id:
            return

        bars = self.data.history()

        if bars.index[-1] != pd.Timestamp(latest):
            log.info("History not yet up to the latest bar. Will retry.")
            return

        # At-most-once per bar: mark it BEFORE acting.
        self.state["last_processed_bar"] = bar_id
        self.save()

        ds = V.make_dataset(bars)

        self.state["last_price"] = float(ds["close"].iloc[-1])

        if "start_time" not in self.state:
            self.state["start_time"] = datetime.fromtimestamp(self.now(), tz=timezone.utc).isoformat()
            self.state["start_equity"] = self.status.get("equity")
            self.state["start_price"] = self.state["last_price"]
            self.save()

        self.score_pending_predictions(ds)

        out = V.fit_predict_latest(ds)

        if out is None:
            log.info("Not enough clean data for a prediction")
            return

        self.state.setdefault("pending_predictions", []).append({
            "bar_time": bar_id,
            "probability": float(out["probability"]),
            "base_rate": float(out["base_rate"]),
            "trend_up": bool(out["trend_up"]),
            "rsi": float(out["rsi"]),
            "atr_pct": float(out["atr_pct"]),
            "close": float(out["close"]),
        })
        self.save()

        allowed, edge, tag, note = self.entry_decision()

        signal = bool(
            allowed
            and V.entry_allowed(
                out["probability"], out["base_rate"], edge,
                out["trend_up"], out["rsi"], out["atr_pct"],
            )
        )

        self.status["last_signal"] = {
            "bar": bar_id,
            "probability": round(out["probability"], 4),
            "base_rate": round(out["base_rate"], 4),
            "needs_at_least": round(min(out["base_rate"] + (edge if edge is not None else 0), 0.95), 4)
            if edge is not None else None,
            "gate": note,
            "signal": signal,
        }

        log.info(
            "BAR %s P=%.3f base=%.3f gate=[%s] signal=%s",
            bar_id, out["probability"], out["base_rate"], note, signal,
        )

        if signal and allow_entry:
            self.try_enter(tag)

    def score_pending_predictions(self, ds):
        pending = self.state.get("pending_predictions", [])
        keep = []
        forward_bars = V.LABEL_FORWARD_BARS

        for p in pending:
            signal_time = pd.Timestamp(p["bar_time"])
            entry_time = signal_time + pd.Timedelta(hours=V.EXECUTION_DELAY_BARS)
            exit_time = signal_time + pd.Timedelta(hours=forward_bars)

            if exit_time in ds.index:
                # Do not score a forward prediction if any bar in its execution
                # window was fabricated to bridge missing market data.
                window = ds.loc[entry_time:exit_time]
                if len(window) != V.PREDICTION_HORIZON + 1 or (
                    "_gap" in window.columns and bool(window["_gap"].astype(bool).any())
                ):
                    continue

                entry_open = float(ds.loc[entry_time, "open"])
                exit_open = float(ds.loc[exit_time, "open"])
                future_return = exit_open / entry_open - 1

                try:
                    if not _file_has_key(self.paths.predictions, p["bar_time"]):
                        _append_row(
                            self.paths.predictions, PREDICTION_HEADER,
                            [
                                p["bar_time"], round(p["probability"], 4), round(p["base_rate"], 4),
                                p["trend_up"], round(p["rsi"], 2), round(p["atr_pct"], 5),
                                p["close"], entry_open, exit_open, round(future_return, 6),
                                int(future_return > V.ROUND_TRIP_COST),
                            ],
                        )
                except OSError as exc:
                    # Usually Windows with predictions.csv open in Excel. Keep it and retry next time.
                    log.warning("Could not write predictions.csv (%s). Is it open in Excel? Will retry.", exc)
                    keep.append(p)

            elif exit_time > ds.index[-1]:
                keep.append(p)

            else:
                log.warning("Dropping unscorable prediction: %s", p["bar_time"])

        self.state["pending_predictions"] = keep
        self.save()

    # ---------- entering ----------

    def try_enter(self, tag):
        cfg = self.cfg
        now = self.now()

        if now < float(self.state.get("no_buy_until", 0)):
            log.info("Stop-out cooldown active")
            return

        if now - float(self.state.get("last_entry_at", 0)) < cfg.buy_cooldown_seconds:
            log.info("Buy cooldown active")
            return

        if int(self.state.get("buys_today", 0)) >= cfg.max_buys_per_day:
            log.info("Daily entry limit reached")
            return

        if self.mgr.position_view() is not None:
            return

        cash = self.broker.get_account().cash
        notional = min(cfg.trade_usd, cfg.max_position_usd, cash)

        if notional < cfg.min_order_usd:
            log.warning("Not enough cash: %.2f", cash)
            return

        if tag == "explore":
            log.warning("EXPLORE MODE entry: no validated edge. Paper plumbing test only.")

        cid = self.mgr.submit_entry(notional, "model_entry", tag)

        if cid:
            self.state["last_entry_at"] = now
            self.state["buys_today"] = int(self.state.get("buys_today", 0)) + 1
            self.save()

    # ---------- supervision ----------

    def startup(self):
        log.info("Bot starting. Reconciling with the broker before doing anything else.")

        try:
            self.mgr.reconcile()
        except Exception:
            # e.g. the network is not up yet right after boot. Every loop reconciles first anyway,
            # and nothing trades until that succeeds, so keep running instead of crashing.
            log.exception("Startup reconciliation failed. The main loop will keep retrying.")

        L = self.mgr.ledger
        log.info("Ledger qty=%.9f avg_cost=%.2f unresolved_orders=%d halts=%s",
                 L["qty"], L["avg_cost"], len(self.mgr.unresolved()), list(self.halts))

    def run_cycle(self):
        """One supervised loop pass. Returns the number of seconds to sleep."""
        self.status.pop("loop_gap_minutes", None)

        now = self.now()
        last = self.state.get("last_cycle_at")

        if last and now - last > max(self.cfg.loop_gap_warn_seconds, 2 * self.last_delay):
            gap = (now - last) / 60
            self.status["loop_gap_minutes"] = round(gap, 1)
            log.warning(
                "LOOP GAP: %.0f minutes since the previous cycle (PC asleep or bot stopped). "
                "Reconciling with the broker before anything else.", gap,
            )

        self.state["last_cycle_at"] = now

        try:
            self.step()
            self.consecutive_errors = 0
            self.clear_halt("repeated_errors", "API is responding again")

        except Exception:
            self.consecutive_errors += 1
            log.exception("Loop error (%d in a row)", self.consecutive_errors)

            if self.consecutive_errors >= self.cfg.error_halt_after:
                try:
                    self.halt("repeated_errors", errors=self.consecutive_errors)
                except Exception:
                    log.exception("Could not record error halt")

        self.write_status()

        if self.consecutive_errors:
            self.last_delay = min(self.cfg.check_every * (2 ** min(self.consecutive_errors, 3)), 1800)
        else:
            self.last_delay = self.cfg.check_every

        return self.last_delay

    def write_status(self):
        report = self.load_edge_report()
        allowed, edge, tag, note = self.entry_decision()

        flags = self.mgr.flags

        out = {
            **self.status,
            "updated_utc": datetime.fromtimestamp(self.now(), tz=timezone.utc).isoformat(),
            "halts": list(self.halts),
            "entry_policy": self.cfg.entry_policy,
            "entries_permitted_by_edge_gate": bool(allowed),
            "edge_gate_note": note,
            "edge_verdict": report.get("verdict") if report else None,
            "unresolved_orders": len(self.mgr.unresolved()),
            "untracked_orders": len(flags["untracked_orders"]),
            "position_mismatch": flags["position_mismatch"],
            "ledger_qty": self.mgr.ledger["qty"],
            "consecutive_errors": self.consecutive_errors,
        }

        try:
            tmp = self.paths.status.with_suffix(".tmp")
            tmp.write_text(json.dumps(_jsonable(out), indent=2), encoding="utf-8")
            replace_with_retry(tmp, self.paths.status)
        except OSError:
            log.exception("Could not write status file")


def install_signal_handlers():
    """`systemctl stop` sends SIGTERM. Treat it exactly like Ctrl+C: log, release the lock, exit cleanly."""
    import signal

    def _terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _terminate)


# ============================================================
# ENTRY POINT
# ============================================================

def main(argv=None):
    import argparse
    from logging.handlers import RotatingFileHandler

    from v8_data import AlpacaData
    from alpaca.trading.client import TradingClient

    parser = argparse.ArgumentParser(description="V8 BTC paper-trading bot")
    parser.add_argument("--dir", default=".", help="folder for state, logs and reports")
    parser.add_argument("--explore", action="store_true",
                        help="PLUMBING TEST: trade on paper WITHOUT a validated edge (tagged 'explore')")
    args = parser.parse_args(argv)

    base = Path(args.dir)
    base.mkdir(parents=True, exist_ok=True)

    guard = SingleInstance(base)

    if not guard.acquire():
        print("Another bot is already running in this folder. Close that window first.")
        return 1

    handler = RotatingFileHandler(base / "bot.log", maxBytes=5_000_000, backupCount=3)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.INFO)

    # PAPER ONLY. Do not add a live switch here.
    trading = TradingClient(os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"], paper=True)

    cfg = BotConfig(entry_policy="paper_explore" if args.explore else "validated_only")
    bot = Bot(AlpacaBroker(trading), AlpacaData(days=730), Paths(base), cfg)

    print("=" * 50)
    print(" BTC BOT V8 (paper only)")
    print("=" * 50)
    print("Folder:", base.resolve())
    print("Entry policy:", cfg.entry_policy)

    if args.explore:
        print("*** EXPLORE MODE: trading WITHOUT a validated edge. This tests plumbing only.")
        print("*** Results from this mode are not evidence that the strategy works.")

    allowed, edge, tag, note = bot.entry_decision()
    print("Entries allowed right now:", allowed, "-", note)
    print("Create a file named STOP to halt. Ctrl+C to quit.")
    print("=" * 50)

    install_signal_handlers()
    bot.startup()

    try:
        while True:
            time.sleep(bot.run_cycle())
    except KeyboardInterrupt:
        log.info("Bot stopped manually")
        print("\nStopped.")


if __name__ == "__main__":
    import sys

    sys.exit(main() or 0)
