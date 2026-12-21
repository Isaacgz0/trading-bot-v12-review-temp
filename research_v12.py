"""
Run V12 statistical validation and write edge_report_v12.json. Existing V11 reports are not accepted.

    python research_v12.py                       # download 730 days of BTC/USD, validate
    python research_v12.py --days 540
    python research_v12.py --csv bars.csv        # your own hourly bars
    python research_v12.py --synthetic edge      # demo on fake data (cannot unlock the bot)
    python research_v12.py --synthetic noedge

How to read the result
  EDGE_LIKELY   positive after costs in a final period nobody tuned on, robust to higher
                costs, better than entering with no model, consistent across periods.
  INCONCLUSIVE  not enough evidence either way.
  NO_EDGE       the strategy probably does not work. This is the expected answer.

The final test period is a one-shot exam. V12 permits one look only. Every run is recorded in
research_history.json; re-running on mostly-the-same final period counts as another look,
and after MAX_FINAL_LOOKS looks an EDGE_LIKELY verdict is downgraded to INCONCLUSIVE.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import v12_validation as V

MAX_FINAL_LOOKS = 1
OVERLAP_THRESHOLD = 0.5


def overlap_fraction(a_start, a_end, b_start, b_end):
    a0, a1 = pd.Timestamp(a_start), pd.Timestamp(a_end)
    b0, b1 = pd.Timestamp(b_start), pd.Timestamp(b_end)

    inter = (min(a1, b1) - max(a0, b0)).total_seconds()
    length = (a1 - a0).total_seconds()

    if length <= 0 or inter <= 0:
        return 0.0

    return inter / length


def load_history(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []


def apply_contamination_rules(report, history):
    """Counts how often (nearly) the same final period has been evaluated, and enforces the limit."""
    fin = report.get("final_test")

    if not fin:
        report["final_test_looks"] = 0
        return report

    prior = [
        h for h in history
        if overlap_fraction(fin["start"], fin["end"], h["final_start"], h["final_end"]) >= OVERLAP_THRESHOLD
    ]

    looks = len(prior) + 1
    report["final_test_looks"] = looks

    if looks > 1:
        report.setdefault("reasons", []).append(
            f"The final test period has now been evaluated {looks} times. "
            "Repeated looks make a good result less trustworthy."
        )

    if report["verdict"] == "EDGE_LIKELY" and looks > MAX_FINAL_LOOKS:
        report["verdict"] = "INCONCLUSIVE"
        report["reasons"].append(
            f"Downgraded: more than {MAX_FINAL_LOOKS} looks at (nearly) the same final period. "
            "Wait for substantially new data."
        )

    return report


def format_summary(r):
    out = []
    add = out.append

    add("=" * 60)
    add(f" VERDICT: {r['verdict']}")
    add("=" * 60)

    for reason in r.get("reasons", []):
        add(f"  - {reason}")

    add("")
    add(f"Data: {r.get('data_start', '')[:10]} to {r.get('data_end', '')[:10]} ({r.get('n_bars')} hourly bars, source: {r.get('source')})")
    add(f"Gap-filled hours excluded from samples: {r.get('gap_bars', 0)}   Valid feature rows: {r.get('valid_feature_rows', 'n/a')}")
    add(f"Assumed round-trip cost: {r.get('round_trip_cost_pct'):.2f}%   Walk-forward folds: {r.get('n_folds')}   Embargo: {r.get('embargo_bars')}h")

    if "selection" not in r:
        return "\n".join(out)

    add("")
    add("THRESHOLD SELECTION (chosen on the selection period only)")
    add("  edge   trades  expectancy  stressed  profit-factor  result")
    for row in r["selection"]["threshold_table"]:
        def f(x, spec):
            return "   n/a " if x is None else spec.format(x)

        add(
            f"  {row['edge']:+.2f}  {row.get('n_trades', 0):>6}  {f(row.get('expectancy'), '{:+8.3%}')}  "
            f"{f(row.get('stress_expectancy'), '{:+8.3%}')}  {f(row.get('profit_factor'), '{:10.2f}')}   "
            f"{'PASS' if row['passes'] else row['reason']}"
        )

    add(f"  Chosen edge: {r['buy_edge']}")

    for name, label in (("development", "DEVELOPMENT"), ("selection", "SELECTION"), ("final_test", "FINAL TEST (untouched)")):
        p = r[name]
        pred = p["predictions"]
        add("")
        add(f"{label}   {p['start'][:10]} to {p['end'][:10]}")

        if pred.get("brier_skill_score") is not None:
            add(f"  Brier skill {pred['brier_skill_score']:+.4f}   calibration error {pred['calibration_error']:.4f}   event rate {pred['event_rate']:.1%}")
            if pred.get("precision") is not None:
                add(f"  Precision {pred['precision']:.1%}   Recall {pred['recall']:.1%}   signals {pred.get('n_signals')}")

        t = p.get("trades_at_chosen_edge")
        if t and t.get("n_trades"):
            add(f"  Trades {t['n_trades']}   expectancy {t['expectancy']:+.3%} (${t['expectancy_usd']:+.2f}/trade)   win rate {t['win_rate']:.0%}")
            add(f"  Profit factor {t['profit_factor']:.2f}   max drawdown ${t['max_drawdown_usd']:.2f}   Sharpe {t['sharpe_daily']:.2f}   t-stat {t['t_stat']:.2f}")
            add(f"  Under 1.5x costs: {t.get('stress_expectancy'):+.3%}")
            if t.get("ci95_low") is not None:
                add(f"  95% bootstrap interval for the average trade: {t['ci95_low']:+.3%} to {t['ci95_high']:+.3%}   (chance it is really <= 0: {t['p_not_positive']:.1%})")
            if t.get("trades_per_week") is not None:
                add(f"  Frequency: about {t['trades_per_week']:.1f} trades per week")
        elif t is not None:
            add("  No trades at the chosen threshold.")

        if p.get("no_model_expectancy") is not None:
            add(f"  No-model baseline (enter every 3h): {p['no_model_expectancy']:+.3%}")
        if p.get("buy_and_hold"):
            add(f"  Buy & hold over the period: {p['buy_and_hold']['return_pct']:+.1f}%")

    cal = r["final_test"]["predictions"].get("calibration")
    if cal:
        add("")
        add("CALIBRATION (final test): does 'P = 30%' really mean 30%?")
        add("  bucket    n    predicted   actual")
        for b in cal:
            add(f"   {b['bucket'] + 1}/5   {b['n']:>5}    {b['mean_predicted']:6.1%}    {b['observed_rate']:6.1%}")

    if r.get("final_test_looks", 1) > 1:
        add("")
        add(f"Final test period evaluated {r['final_test_looks']} times so far.")

    return "\n".join(out)


def run(args, now=None):
    base = Path(args.dir)
    base.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        bars = V.synthetic_bars(n=12000, edge=(args.synthetic == "edge"), seed=args.seed)
        source = "synthetic"
        out_name = "edge_report_SYNTHETIC.json"
    elif args.csv:
        from v8_data import load_csv
        bars = load_csv(args.csv)
        source = "csv"
        out_name = "edge_report_v12.json"
    else:
        from v8_data import AlpacaData
        bars = AlpacaData(days=args.days).history()
        source = "alpaca"
        out_name = "edge_report_v12.json"

    report = V.run_research(bars)
    report["source"] = source
    report["generated_utc"] = (now or datetime.now(timezone.utc)).isoformat()

    history_path = base / "research_history_v12.json"
    # Prior V11/V8 final periods were already inspected. They remain contamination
    # evidence even though V12 has a new config hash and corrected methodology.
    legacy_history_path = base / "research_history.json"
    history = (
        load_history(legacy_history_path) + load_history(history_path)
        if source != "synthetic" else []
    )

    report = apply_contamination_rules(report, history)

    if source != "synthetic" and "final_test" in report:
        history.append({
            "generated_utc": report["generated_utc"],
            "final_start": report["final_test"]["start"],
            "final_end": report["final_test"]["end"],
            "config_hash": report["config_hash"],
            "verdict": report["verdict"],
            "buy_edge": report.get("buy_edge"),
        })
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    (base / out_name).write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report, base / out_name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--csv")
    parser.add_argument("--synthetic", choices=["edge", "noedge"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--dir", default=".")
    args = parser.parse_args(argv)

    report, path = run(args)

    print(format_summary(report))
    print(f"\nWrote {path}")

    if report.get("source") == "synthetic":
        print("This was FAKE data. The bot ignores this file by design.")


if __name__ == "__main__":
    main()
