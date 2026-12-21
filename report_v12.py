"""
Daily performance report.

    python report_v12.py            # print it
    python report_v12.py --write    # also save daily_reports/<date>.txt
    python report_v12.py --dir path # report on another bot folder

The bot also writes one automatically at each UTC day change.

Three kinds of evidence are kept apart on purpose:
  1. What the edge report (historical research) concluded.
  2. What the bot actually did on the paper account.
  3. A FORWARD test: the entry rule applied to every live prediction the bot logged,
     whether or not it traded. This is the only evidence that no one tuned against.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import v12_validation as V


def _load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _fmt(x, spec="{:.4f}", none="n/a"):
    return none if x is None else spec.format(x)


def _section(lines, title):
    lines += ["", "=" * 50, title, "=" * 50]


def _health(lines, status, edge):
    _section(lines, "HEALTH")

    if not status:
        lines.append("No status.json yet. Is the bot running?")
        return

    updated = status.get("updated_utc")
    if updated:
        minutes = (datetime.now(timezone.utc) - pd.Timestamp(updated).to_pydatetime()).total_seconds() / 60
        lines.append(f"Last heartbeat: {minutes:.0f} min ago" + ("   <-- STALE: bot stopped or PC asleep?" if minutes > 20 else ""))

    lines.append(f"Equity: {status.get('equity')}")
    lines.append(f"Halts: {', '.join(status.get('halts') or []) or 'none'}")

    blocked = status.get("blocked")
    if blocked:
        lines.append(f"Trading blocked by: {blocked}")

    lines.append(f"Entry policy: {status.get('entry_policy')}")
    lines.append(f"Edge gate: {'OPEN' if status.get('entries_permitted_by_edge_gate') else 'CLOSED'} ({status.get('edge_gate_note')})")

    if status.get("entry_policy") == "paper_explore":
        lines.append("NOTE: explore mode trades WITHOUT a validated edge (paper plumbing test).")

    if status.get("position_mismatch"):
        lines.append("WARNING: broker position does not match the bot's ledger.")
    if status.get("untracked_orders"):
        lines.append(f"WARNING: {status['untracked_orders']} open order(s) the bot did not create.")
    if status.get("loop_gap_minutes"):
        lines.append(f"Note: the bot loop was away for {status['loop_gap_minutes']:.0f} minutes before the latest cycle (PC asleep?).")
    if status.get("consecutive_errors"):
        lines.append(f"WARNING: {status['consecutive_errors']} consecutive loop errors.")


def _edge_section(lines, edge):
    _section(lines, "HISTORICAL EDGE REPORT (research_v12.py)")

    if not edge:
        lines.append("No edge_report_v12.json. The bot will not trade until you run research_v12.py.")
        return

    age = None
    if edge.get("generated_utc"):
        age = (datetime.now(timezone.utc) - pd.Timestamp(edge["generated_utc"]).to_pydatetime()).days

    lines.append(f"Verdict: {edge.get('verdict')}   (report is {age} days old)")

    for reason in edge.get("reasons", []):
        lines.append(f"  - {reason}")

    if edge.get("config_hash") != V.model_config_hash():
        lines.append("WARNING: this report was made for a different model/config. The bot ignores it.")

    fin = edge.get("final_test") or {}
    pred = fin.get("predictions") or {}
    trades = fin.get("trades_at_chosen_edge") or {}

    if pred:
        lines.append(f"Final test: Brier skill {_fmt(pred.get('brier_skill_score'))}, "
                     f"calibration error {_fmt(pred.get('calibration_error'))}")
    if trades and trades.get("n_trades"):
        lines.append(f"Final test trades: n={trades['n_trades']}, expectancy {_fmt(trades.get('expectancy'), '{:+.3%}')}, "
                     f"profit factor {_fmt(trades.get('profit_factor'), '{:.2f}')}, t={_fmt(trades.get('t_stat'), '{:.2f}')}")

    if trades and trades.get("ci95_low") is not None:
        lines.append(f"Final test 95% interval for the average trade: {trades['ci95_low']:+.3%} to {trades['ci95_high']:+.3%}"
                     + (f"; about {trades['trades_per_week']:.1f} trades/week" if trades.get("trades_per_week") is not None else ""))

    if edge.get("final_test_looks", 1) > 1:
        lines.append(f"Caution: the final-test period has been evaluated {edge['final_test_looks']} times.")


def _paper_trades(lines, base):
    _section(lines, "PAPER TRADES (what the bot actually did)")

    path = base / "trades.csv"
    if not path.exists():
        lines.append("No closed trades yet.")
        return

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        lines.append(f"Could not read trades.csv: {exc}")
        return

    if df.empty:
        lines.append("No closed trades yet.")
        return

    required = {"closed_utc", "entry_avg_cost", "qty", "est_net_pnl"}
    missing = required - set(df.columns)
    if missing:
        lines.append(f"trades.csv missing expected columns: {sorted(missing)}")
        return

    df["closed"] = pd.to_datetime(df["closed_utc"], utc=True, errors="coerce")
    df = df[df["closed"].notna()].copy()
    if df.empty:
        lines.append("No valid closed trades yet.")
        return

    numeric = ["entry_avg_cost", "qty", "est_net_pnl"]
    for column in numeric:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=numeric).copy()
    if df.empty:
        lines.append("No trades with valid numeric values yet.")
        return

    cost_basis = (df["entry_avg_cost"] * df["qty"]).replace(0, np.nan)
    df["net_return"] = df["est_net_pnl"] / cost_basis

    m = V.trade_metrics(df.rename(columns={"closed": "exit_time"})[["exit_time", "net_return"]].dropna())

    cost_parts = []
    if "est_fees" in df.columns:
        fees = pd.to_numeric(df["est_fees"], errors="coerce").sum()
        cost_parts.append(f"fees ${fees:.2f}")
    if "est_slippage" in df.columns:
        slippage = pd.to_numeric(df["est_slippage"], errors="coerce").sum()
        cost_parts.append(f"slippage ${slippage:.2f}")
    cost_note = f"   ({', '.join(cost_parts)})" if cost_parts else ""

    lines.append(f"Exit fills: {len(df)}  (partial fills count separately)")
    lines.append(f"Estimated net P&L: ${df['est_net_pnl'].sum():+.2f}{cost_note}")

    if m.get("n_trades"):
        lines.append(f"Win rate {_fmt(m.get('win_rate'), '{:.0%}')}, expectancy {_fmt(m.get('expectancy'), '{:+.3%}')}/trade, "
                     f"profit factor {_fmt(m.get('profit_factor'), '{:.2f}')}, max drawdown ${_fmt(m.get('max_drawdown_usd'), '{:.2f}')}")

    if "tag" in df.columns:
        lines.append("By tag:   " + ", ".join(
            f"{k}: {len(g)} fills ${g['est_net_pnl'].sum():+.2f}" for k, g in df.groupby(df["tag"].fillna("none"))
        ))
    if "reason" in df.columns:
        lines.append("By reason: " + ", ".join(
            f"{k}: {len(g)} (${g['est_net_pnl'].sum():+.2f})" for k, g in df.groupby(df["reason"].fillna("unknown"))
        ))

    daily = df.groupby(df["closed"].dt.date)["est_net_pnl"].agg(["count", "sum"]).tail(7)
    lines.append("")
    lines.append("Last days:   fills   net P&L")
    for day, row in daily.iterrows():
        lines.append(f"  {day}   {int(row['count']):>4}   ${row['sum']:+.2f}")


def _forward_test(lines, base, edge):
    _section(lines, "FORWARD TEST (entry rule applied to every logged prediction)")

    path = base / "predictions.csv"
    if not path.exists():
        lines.append("No scored predictions yet.")
        return

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        lines.append(f"Could not read predictions.csv: {exc}")
        return

    if len(df) == 0:
        lines.append("No scored predictions yet.")
        return

    required = {
        "bar_time", "probability", "base_rate", "trend_up",
        "rsi", "atr_pct", "exceeded_cost",
    }
    missing = required - set(df.columns)
    if missing:
        lines.append(f"predictions.csv missing expected columns: {sorted(missing)}")
        return

    for column in ("probability", "base_rate", "rsi", "atr_pct", "exceeded_cost"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=["probability", "base_rate", "rsi", "atr_pct", "exceeded_cost"])
    if df.empty:
        lines.append("No predictions with valid numeric values yet.")
        return

    df["bar_time"] = pd.to_datetime(df["bar_time"], utc=True, errors="coerce")
    df = df[df["bar_time"].notna()].set_index("bar_time").sort_index()
    if len(df) == 0:
        lines.append("No valid scored predictions yet.")
        return

    df["trend_up"] = df["trend_up"].astype(str).str.lower().eq("true")
    df = df.rename(columns={"probability": "prob", "exceeded_cost": "target"})

    use_edge = edge.get("buy_edge") if edge else None
    if use_edge is None:
        use_edge = 0.08
        lines.append(f"(No validated threshold; showing the default edge of {use_edge:+.2f} for reference.)")

    lines.append(f"Scored predictions: {len(df)}   from {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}")

    pm = V.prediction_metrics(df, use_edge)

    if pm.get("brier") is not None:
        lines.append(f"Brier skill vs constant guess: {_fmt(pm['brier_skill_score'])}   (above 0 = better than guessing the base rate)")
        lines.append(f"Calibration error: {_fmt(pm['calibration_error'])}   Precision {_fmt(pm.get('precision'), '{:.1%}')}, Recall {_fmt(pm.get('recall'), '{:.1%}')} at the entry rule")
        lines.append("")
        lines.append("Probability bucket   n    predicted   actual")
        for b in pm["calibration"]:
            lines.append(f"  {b['bucket'] + 1}/5            {b['n']:>4}   {b['mean_predicted']:.1%}      {b['observed_rate']:.1%}")
    else:
        lines.append("Fewer than 30 scored predictions: calibration not meaningful yet.")

    mask = V.entry_mask(df, use_edge)
    trades = V.simulate_trades(df, mask)
    naive = V.naive_expectancy(df)
    tm = V.trade_metrics(trades)

    lines.append("")
    if tm.get("n_trades"):
        lines.append(f"Hypothetical trades: {tm['n_trades']}, expectancy {_fmt(tm['expectancy'], '{:+.3%}')} after costs, "
                     f"profit factor {_fmt(tm['profit_factor'], '{:.2f}')}, block-bootstrap 95% CI "
                     f"{_fmt(tm.get('ci95_low'), '{:+.3%}')} to {_fmt(tm.get('ci95_high'), '{:+.3%}')}")
        lines.append(f"No-model baseline (enter every 4h): {_fmt(naive, '{:+.3%}')}")
    else:
        lines.append("Hypothetical trades: 0 (the rule has not fired yet).")

    n = tm.get("n_trades", 0)
    if n < V.MIN_TRADES_FINAL:
        lines.append(f"Conclusion: only {n} hypothetical trades. Need {V.MIN_TRADES_FINAL}+ before this says anything.")
    elif (tm.get("expectancy") or -1) > 0 and (tm.get("ci95_low") or 0) > 0:
        lines.append("Conclusion: forward results are positive and the block-bootstrap interval excludes zero. Keep collecting.")
    elif (tm.get("expectancy") or -1) > 0:
        lines.append("Conclusion: positive so far, but the block-bootstrap interval still includes zero.")
    else:
        lines.append("Conclusion: forward results are NOT positive. Evidence points to no edge.")


def _benchmark(lines, state, status):
    _section(lines, "BOT vs JUST HOLDING BTC")

    start_price, last_price = state.get("start_price"), state.get("last_price")

    if not start_price or not last_price:
        lines.append("Benchmark not started yet.")
        return

    hold = last_price / start_price - 1
    lines.append(f"Since {state.get('start_time')}: BTC {start_price:,.0f} -> {last_price:,.0f} ({hold:+.2%})")
    lines.append(f"Holding ${V.TRADE_USD:.0f} of BTC: ${V.TRADE_USD * hold:+.2f} (before one round trip of costs)")

    start_equity, equity = state.get("start_equity"), status.get("equity")
    if start_equity and equity:
        lines.append(f"Paper account equity change since start: ${equity - start_equity:+.2f}")


def build_report(base="."):
    base = Path(base)
    status = _load_json(base / "status.json")
    state = _load_json(base / "bot_state.json")
    edge = _load_json(base / "edge_report_v12.json")

    lines = [f"BTC BOT V8 DAILY REPORT   {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC"]

    _health(lines, status, edge)
    _edge_section(lines, edge)
    _paper_trades(lines, base)
    _forward_test(lines, base, edge)
    _benchmark(lines, state, status)

    lines += ["", "Short samples prove very little. Trust long, consistent evidence over a good-looking week."]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=".")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    text = build_report(args.dir)
    print(text)

    if args.write:
        out = Path(args.dir) / "daily_reports"
        out.mkdir(exist_ok=True)
        (out / f"{datetime.now(timezone.utc):%Y-%m-%d}.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
