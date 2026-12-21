"""
V8 statistical validation.

Everything here works on a plain DataFrame of hourly bars
(columns: open, high, low, close, volume; UTC DatetimeIndex).
No broker or network code, so it can be tested offline.

The goal is not to find a strategy. The goal is to find out, with evidence,
whether this one has an edge, and to say "NO_EDGE" when it probably doesn't.
"""
import hashlib
import json
import math

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


V12_VERSION = "V12"
PURGED_BOUNDARY_SAMPLES = {"development": 0, "selection": 0}

# ============================================================
# MODEL / STRATEGY DEFINITION  (changing any of this changes config_hash,
# which invalidates an old edge_report.json)
# ============================================================

FAST = 10
SLOW = 30
PREDICTION_HORIZON = 3            # hours; also the fixed holding period
# A signal is known only after its candle closes. The earliest modeled fill is
# the next bar open; exit is the open H bars after that.
EXECUTION_DELAY_BARS = 1
LABEL_FORWARD_BARS = EXECUTION_DELAY_BARS + PREDICTION_HORIZON
EMBARGO = LABEL_FORWARD_BARS
FINAL_T_STAT_MIN = 2.0  # retained for report compatibility; verdict uses block bootstrap CI

FEE_RATE = 0.0025                 # per side (estimate; check Alpaca's schedule)
SLIPPAGE_RATE = 0.0005            # per side (estimate)
ROUND_TRIP_COST = 2 * (FEE_RATE + SLIPPAGE_RATE)
STRESS_COST_MULT = 1.5

MODEL_C = 0.1
MAX_ATR_PCT = 0.035
RSI_MIN, RSI_MAX = 40, 70
TRADE_USD = 100.0

FEATURES = [
    "sma_spread", "rsi", "atr_pct", "return_1",
    "return_3", "return_6", "volatility", "volume_ratio",
]

# ============================================================
# VALIDATION SETTINGS
# ============================================================

MIN_TRAIN_BARS = 1440             # 60 days before the first prediction
TEST_BARS = 168                   # each fold predicts one week, then retrains
MIN_TRAIN_SAMPLES = 500

EDGE_GRID = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]

# OOS predictions are split chronologically: development / threshold selection / final test
DEV_FRACTION = 0.50
SELECTION_FRACTION = 0.25         # remaining 25% is the untouched final test

MIN_TRADES_SELECTION = 25
MIN_TRADES_FINAL = 20
MIN_PROFIT_FACTOR_SELECTION = 1.10


def model_config_hash():
    """Identifies the exact model + cost + rule set an edge report was produced for."""
    payload = {
        "features": FEATURES, "fast": FAST, "slow": SLOW,
        "horizon": PREDICTION_HORIZON, "embargo": EMBARGO,
        "fee": FEE_RATE, "slip": SLIPPAGE_RATE, "c": MODEL_C,
        "atr": MAX_ATR_PCT, "rsi": [RSI_MIN, RSI_MAX],
        "grid": EDGE_GRID, "split": [DEV_FRACTION, SELECTION_FRACTION],
        "min_train": MIN_TRAIN_BARS, "min_train_samples": MIN_TRAIN_SAMPLES,
        "test_bars": TEST_BARS, "dev_fraction": DEV_FRACTION,
        "selection_fraction": SELECTION_FRACTION,
        "min_trades_selection": MIN_TRADES_SELECTION,
        "min_trades_final": MIN_TRADES_FINAL,
        "min_profit_factor_selection": MIN_PROFIT_FACTOR_SELECTION,
        "stress_cost_mult": STRESS_COST_MULT,
        "trade_usd": TRADE_USD,
        "model_family": "standard-scaled-logistic-regression-v1",
        "gap_policy": "exclude-feature-lookback-and-forward-label-v1",
        "bootstrap": "calendar-time-moving-block-v1",
        "label_execution": "signal-close-next-open-to-open-after-horizon-v1",
        "execution_delay_bars": EXECUTION_DELAY_BARS,
        "label_forward_bars": LABEL_FORWARD_BARS,
        "simulation_spacing": "exit-boundary-reentry-v2",
    }
    blob = json.dumps(payload, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


# ============================================================
# FEATURES AND LABELS
# ============================================================

def calculate_indicators(bars):
    df = bars.copy()

    close, high, low = df["close"], df["high"], df["low"]

    df["sma_fast"] = close.rolling(FAST).mean()
    df["sma_slow"] = close.rolling(SLOW).mean()

    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.rolling(14).mean()
    avg_loss = losses.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), 50)
    df["rsi"] = rsi

    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    df["atr"] = true_range.rolling(14).mean()

    df["sma_spread"] = df["sma_fast"] / df["sma_slow"] - 1
    df["atr_pct"] = df["atr"] / close
    df["return_1"] = close.pct_change(1)
    df["return_3"] = close.pct_change(3)
    df["return_6"] = close.pct_change(6)
    df["volatility"] = df["return_1"].rolling(24).std()

    vol_mean = df["volume"].rolling(24).mean().replace(0, np.nan)
    df["volume_ratio"] = df["volume"] / vol_mean

    return df


def make_dataset(bars):
    """Indicators + labels, excluding rows contaminated by fabricated gap bars."""
    df = calculate_indicators(bars)

    # The signal is generated after bar t closes. A market order cannot honestly
    # be assumed filled at that already-known close. Model entry at open[t+1]
    # and exit at open[t+1+H], i.e. H full hours later.
    entry_open = df["open"].shift(-EXECUTION_DELAY_BARS)
    exit_open = df["open"].shift(-LABEL_FORWARD_BARS)
    df["entry_open"] = entry_open
    df["exit_open"] = exit_open
    df["future_return"] = exit_open / entry_open - 1
    df["target"] = (df["future_return"] > ROUND_TRIP_COST).astype(float).where(
        df["future_return"].notna()
    )
    df["trend_up"] = df["sma_fast"] > df["sma_slow"]

    gap = (
        bars["_gap"].reindex(df.index).fillna(True).astype(bool)
        if "_gap" in bars.columns
        else pd.Series(False, index=df.index)
    )
    # A gap affects rolling features until the longest lookback has moved past it.
    feature_gap = gap.rolling(SLOW, min_periods=1).max().astype(bool)
    # It also invalidates labels whose future holding window crosses the gap.
    future_gap = pd.Series(False, index=df.index, dtype=bool)
    for step in range(1, LABEL_FORWARD_BARS + 1):
        future_gap |= gap.shift(-step, fill_value=False).astype(bool)
    df["data_valid"] = ~(feature_gap | future_gap)

    return df


def _clean_features(ds):
    clean = ds[FEATURES].replace([np.inf, -np.inf], np.nan)
    if "data_valid" in ds.columns:
        clean = clean.where(ds["data_valid"].astype(bool), np.nan)
    return clean


def fit_model(X, y):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=MODEL_C, max_iter=1000),
    )
    model.fit(X, y)
    return model


def _p_positive(model, X):
    idx = list(model.classes_).index(1)
    return model.predict_proba(X)[:, idx]


# ============================================================
# ENTRY RULE (single definition, used by backtest AND live bot)
# ============================================================

def entry_allowed(prob, base_rate, edge, trend_up, rsi, atr_pct):
    level = min(base_rate + edge, 0.95)
    return bool(
        prob >= level
        and trend_up
        and RSI_MIN < rsi < RSI_MAX
        and atr_pct <= MAX_ATR_PCT
    )


def entry_mask(oos, edge):
    level = (oos["base_rate"] + edge).clip(upper=0.95)
    return (
        (oos["prob"] >= level)
        & oos["trend_up"].astype(bool)
        & (oos["rsi"] > RSI_MIN) & (oos["rsi"] < RSI_MAX)
        & (oos["atr_pct"] <= MAX_ATR_PCT)
    )


def fit_predict_latest(ds):
    """Live use: train on every labeled row, predict the newest completed candle."""
    X = _clean_features(ds)
    ok = X.notna().all(axis=1)
    y = ds["target"]

    train_mask = ok & y.notna()
    Xtr, ytr = X[train_mask], y[train_mask]

    if len(ytr) < MIN_TRAIN_SAMPLES or ytr.nunique() < 2:
        return None

    # Note: for the latest live candle, future_gap is False because forward bars
    # do not exist yet; check feature validity directly without requiring future bars.
    latest_df = ds[FEATURES].iloc[[-1]].replace([np.inf, -np.inf], np.nan)
    if "_gap" in ds.columns:
        gap = ds["_gap"].fillna(True).astype(bool)
        if bool(gap.iloc[-SLOW:].any()):
            return None
    if latest_df.isna().any().any():
        return None

    model = fit_model(Xtr, ytr)
    row = ds.iloc[-1]

    return {
        "probability": float(_p_positive(model, latest_df)[0]),
        "base_rate": float(ytr.mean()),
        "n_train": int(len(ytr)),
        "trend_up": bool(row["trend_up"]),
        "rsi": float(row["rsi"]),
        "atr_pct": float(row["atr_pct"]),
        "close": float(row["close"]),
    }


# ============================================================
# EXPANDING-WINDOW WALK-FORWARD WITH EMBARGO
# ============================================================

def walk_forward(ds, min_train=MIN_TRAIN_BARS, test_size=TEST_BARS, embargo=EMBARGO):
    """
    Fold k: train on rows [0, T), skip `embargo` rows, predict rows [T+embargo, T+embargo+test_size).
    Then T grows by test_size (expanding window). Every prediction comes from a model
    that only saw earlier data, and no training label window overlaps a test label window.
    """
    X = _clean_features(ds)
    ok = X.notna().all(axis=1)
    y = ds["target"]
    n = len(ds)

    parts = []
    fold = 0
    T = min_train

    while T + embargo < n:
        train_mask = ok.iloc[:T] & y.iloc[:T].notna()
        Xtr, ytr = X.iloc[:T][train_mask], y.iloc[:T][train_mask]

        t0 = T + embargo
        t1 = min(t0 + test_size, n)
        test_ok = ok.iloc[t0:t1]

        if len(ytr) >= MIN_TRAIN_SAMPLES and ytr.nunique() == 2 and test_ok.any():
            model = fit_model(Xtr, ytr)
            Xte = X.iloc[t0:t1][test_ok]

            frame = ds.iloc[t0:t1].loc[
                Xte.index, ["close", "future_return", "target", "trend_up", "rsi", "atr_pct"]
            ].copy()
            frame["prob"] = _p_positive(model, Xte)
            frame["base_rate"] = float(ytr.mean())
            frame["fold"] = fold
            frame["train_end"] = ds.index[T - 1]
            parts.append(frame)
            fold += 1

        T += test_size

    if not parts:
        return pd.DataFrame()

    return pd.concat(parts)


# ============================================================
# TRADE SIMULATION AND METRICS
# ============================================================

def simulate_trades(period, mask, cost_mult=1.0):
    """Sequential fixed-horizon trades with re-entry at the prior exit open."""
    cand = period[mask & period["future_return"].notna()]
    exit_delay = pd.Timedelta(hours=LABEL_FORWARD_BARS)
    signal_spacing = pd.Timedelta(hours=PREDICTION_HORIZON)
    rows = []
    free_signal_at = None
    for t, r in cand.iterrows():
        if free_signal_at is not None and t < free_signal_at:
            continue
        rows.append((t + exit_delay, float(r["future_return"]) - ROUND_TRIP_COST * cost_mult))
        free_signal_at = t + signal_spacing
    return pd.DataFrame(rows, columns=["exit_time", "net_return"])


def _num(x):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return x


def bootstrap_mean_ci(returns, n_boot=4000, seed=12345, level=0.95,
                      block_length=None, exit_times=None):
    """Non-circular moving-block bootstrap; calendar-time blocks when exit_times are supplied."""
    r = np.asarray(returns, dtype=float)
    finite = np.isfinite(r)
    r = r[finite]
    if len(r) < 5:
        return None, None, None

    if exit_times is None:
        n = len(r)
        if block_length is None:
            block_length = max(2, int(round(n ** (1 / 3))))
        block_length = max(1, min(int(block_length), max(1, n // 2)))
        starts_max = n - block_length
        blocks_needed = int(math.ceil(n / block_length))
        rng = np.random.default_rng(seed)
        offsets = np.arange(block_length)
        starts = rng.integers(0, starts_max + 1, size=(n_boot, blocks_needed))
        indices = (starts[..., None] + offsets).reshape(n_boot, -1)[:, :n]
        means = r[indices].mean(axis=1)
    else:
        times = pd.to_datetime(
            pd.Series(exit_times).iloc[np.flatnonzero(finite)],
            utc=True, errors="coerce"
        )
        valid = times.notna().to_numpy()
        r, times = r[valid], times[valid]
        if len(r) < 5:
            return None, None, None
        frame = pd.DataFrame({"time": times.to_numpy(), "ret": r})
        hourly = frame.groupby(frame["time"].dt.floor("h"))["ret"].agg(["sum", "count"])
        full_index = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h", tz="UTC")
        hourly = hourly.reindex(full_index, fill_value=0)
        sums = hourly["sum"].to_numpy(dtype=float)
        counts = hourly["count"].to_numpy(dtype=float)
        n_hours = len(sums)
        if n_hours < 2:
            return None, None, None
        if block_length is None:
            block_length = max(24, int(round(n_hours ** (1 / 3))))
        block_length = max(1, min(int(block_length), max(1, n_hours // 2)))
        blocks_needed = int(math.ceil(n_hours / block_length))
        max_start = n_hours - block_length
        rng = np.random.default_rng(seed)
        offsets = np.arange(block_length)
        estimates = []
        attempts = 0
        max_attempts = max(n_boot * 20, 1000)
        while len(estimates) < n_boot and attempts < max_attempts:
            batch = min(256, n_boot - len(estimates))
            starts = rng.integers(0, max_start + 1, size=(batch, blocks_needed))
            indices = (starts[..., None] + offsets).reshape(batch, -1)[:, :n_hours]
            total = sums[indices].sum(axis=1)
            count = counts[indices].sum(axis=1)
            good = count > 0
            estimates.extend((total[good] / count[good]).tolist())
            attempts += batch
        if len(estimates) < max(100, n_boot // 2):
            return None, None, None
        means = np.asarray(estimates[:n_boot], dtype=float)

    lo, hi = np.percentile(
        means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100]
    )
    return float(lo), float(hi), float((means <= 0).mean())


def trade_metrics(trades):
    n = len(trades)

    if n == 0:
        return {"n_trades": 0}

    r = trades["net_return"].astype(float)
    pnl = r * TRADE_USD

    mean = float(r.mean())
    std = float(r.std(ddof=1)) if n > 1 else 0.0
    stderr = std / math.sqrt(n) if n > 1 else None
    t_stat = mean / stderr if stderr and stderr > 0 else None

    gains = float(r[r > 0].sum())
    losses = float(-r[r < 0].sum())
    profit_factor = (gains / losses) if losses > 0 else (99.0 if gains > 0 else 0.0)

    # equity curve in USD, ordered by exit time
    ordered = pnl.set_axis(trades["exit_time"]).sort_index()
    curve = ordered.cumsum()
    peak = np.maximum.accumulate(np.concatenate([[0.0], curve.values]))[1:]
    max_dd = float((peak - curve.values).max())

    # daily Sharpe over the whole span (days without trades count as zero)
    days = pd.date_range(
        trades["exit_time"].min().floor("D"), trades["exit_time"].max().floor("D"), freq="D"
    )
    daily = ordered.groupby(ordered.index.floor("D")).sum().reindex(days, fill_value=0.0)
    d_std = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    sharpe = float(daily.mean() / d_std * math.sqrt(365)) if d_std > 0 else 0.0

    ci_low, ci_high, p_not_positive = bootstrap_mean_ci(r.values, exit_times=trades["exit_time"])

    return {
        "n_trades": int(n),
        "ci95_low": _num(ci_low),
        "ci95_high": _num(ci_high),
        "p_not_positive": _num(p_not_positive),
        "win_rate": _num((r > 0).mean()),
        "expectancy": _num(mean),                 # mean net return per trade
        "expectancy_usd": _num(mean * TRADE_USD),
        "std": _num(std),
        "stderr": _num(stderr),
        "t_stat": _num(t_stat),
        "profit_factor": _num(profit_factor),
        "max_drawdown_usd": _num(max_dd),
        "sharpe_daily": _num(sharpe),
        "total_pnl_usd": _num(pnl.sum()),
    }


def prediction_metrics(period, edge=None):
    """Brier skill, calibration (5 buckets), precision/recall."""
    ev = period[period["target"].notna()]

    if len(ev) < 30:
        return {"n_predictions": int(len(ev))}

    y = ev["target"].astype(float).values
    p = ev["prob"].astype(float).values
    ref = ev["base_rate"].astype(float).values   # constant guess = the fold's training base rate

    brier = float(np.mean((p - y) ** 2))
    brier_ref = float(np.mean((ref - y) ** 2))
    bss = 1 - brier / brier_ref if brier_ref > 0 else None

    # five equal-count probability buckets
    buckets = []
    ece = 0.0
    try:
        q = pd.qcut(pd.Series(p), 5, labels=False, duplicates="drop")
    except ValueError:
        q = pd.Series(np.zeros(len(p), dtype=int))

    for b in sorted(q.unique()):
        sel = (q == b).values
        n_b = int(sel.sum())
        pred = float(p[sel].mean())
        obs = float(y[sel].mean())
        ece += n_b / len(p) * abs(pred - obs)
        buckets.append({"bucket": int(b), "n": n_b, "mean_predicted": pred, "observed_rate": obs})

    out = {
        "n_predictions": int(len(ev)),
        "brier": _num(brier),
        "brier_reference": _num(brier_ref),
        "brier_skill_score": _num(bss),
        "calibration_error": _num(ece),
        "calibration": buckets,
        "event_rate": _num(y.mean()),
    }

    if edge is not None:
        sig = entry_mask(ev, edge).values
        actual = y == 1
        tp = int((sig & actual).sum())
        out["precision"] = _num(tp / sig.sum()) if sig.sum() > 0 else None
        out["recall"] = _num(tp / actual.sum()) if actual.sum() > 0 else None
        out["n_signals"] = int(sig.sum())

    return out


def buy_and_hold(period):
    if len(period) < 2:
        return None
    gross = float(period["close"].iloc[-1] / period["close"].iloc[0] - 1)
    return {
        "return_pct": _num(gross * 100),
        "net_return_pct_after_one_round_trip": _num((gross - ROUND_TRIP_COST) * 100),
    }


# ============================================================
# THRESHOLD SELECTION AND FINAL VERDICT
# ============================================================

def evaluate_edge(period, edge):
    mask = entry_mask(period, edge)

    realistic = simulate_trades(period, mask, 1.0)
    stressed = simulate_trades(period, mask, STRESS_COST_MULT)

    m = trade_metrics(realistic)
    m["stress_expectancy"] = _num(stressed["net_return"].mean()) if len(stressed) else None

    span_days = (period.index[-1] - period.index[0]).total_seconds() / 86400 if len(period) > 1 else 0
    m["trades_per_week"] = _num(m.get("n_trades", 0) / (span_days / 7)) if span_days > 0 else None

    return m


def naive_expectancy(period):
    """Average net return of entering at EVERY opportunity (no model at all)."""
    all_rows = pd.Series(True, index=period.index)
    t = simulate_trades(period, all_rows, 1.0)
    return _num(t["net_return"].mean()) if len(t) else None


def _passes_selection(m, naive):
    if m.get("n_trades", 0) < MIN_TRADES_SELECTION:
        return False, "too few trades"
    if (m.get("expectancy") or -1) <= 0:
        return False, "expectancy <= 0 after costs"
    if (m.get("stress_expectancy") or -1) <= 0:
        return False, "negative under stressed costs"
    if naive is not None and m["expectancy"] <= naive:
        return False, "does not beat the no-model baseline"
    if (m.get("profit_factor") or 0) < MIN_PROFIT_FACTOR_SELECTION:
        return False, "profit factor too low"
    return True, "ok"


def select_threshold(sel_period):
    naive = naive_expectancy(sel_period)
    table = []
    best = None

    for edge in EDGE_GRID:
        m = evaluate_edge(sel_period, edge)
        ok, why = _passes_selection(m, naive)

        # Select on the block-bootstrap lower confidence bound, not an IID standard
        # error that assumes nearby trade outcomes are independent.
        score = m.get("ci95_low") if ok else None

        table.append({"edge": edge, "passes": ok, "reason": why, "score": _num(score), **m})

        if ok and score is not None and (best is None or score > best["score"]):
            best = {"edge": edge, "score": score}

    return (best["edge"] if best else None), table, naive


def final_verdict(dev, final, edge):
    """Applies the LOCKED threshold to the untouched final period. Returns (verdict, reasons)."""
    reasons = []

    if edge is None:
        return "NO_EDGE", ["No entry threshold passed the selection-period tests."]

    m = evaluate_edge(final, edge)
    naive = naive_expectancy(final)
    pm = prediction_metrics(final, edge)
    dev_m = evaluate_edge(dev, edge)

    n = m.get("n_trades", 0)

    if n < MIN_TRADES_FINAL:
        return "INCONCLUSIVE", [f"Only {n} final-test trades (need {MIN_TRADES_FINAL}). Not enough evidence either way."]

    failed = False

    if (m.get("expectancy") or -1) <= 0:
        reasons.append("Final-test expectancy is not positive after realistic costs.")
        failed = True
    if (m.get("stress_expectancy") or -1) <= 0:
        reasons.append("Edge disappears under 1.5x stressed costs (fragile).")
        failed = True
    if naive is not None and (m.get("expectancy") or -1) <= naive:
        reasons.append("Does not beat entering with no model at all.")
        failed = True
    if (m.get("profit_factor") or 0) < 1.0:
        reasons.append("Profit factor below 1.")
        failed = True
    if (pm.get("brier_skill_score") or -1) <= 0:
        reasons.append("Probabilities are no better than a constant guess (Brier skill <= 0).")
        failed = True

    if failed:
        return "NO_EDGE", reasons

    if (dev_m.get("n_trades", 0) >= 10) and (dev_m.get("expectancy") or -1) <= 0:
        return "INCONCLUSIVE", ["Positive in the final period but not in the development period (inconsistent)."]

    if m.get("ci95_low") is None or m["ci95_low"] <= 0:
        return "INCONCLUSIVE", [
            "Positive on average, but the 95% bootstrap interval for the average trade includes zero "
            f"(low end {m.get('ci95_low')}). Luck cannot be ruled out."
        ]

    return "EDGE_LIKELY", [
        f"Positive after costs in the untouched final period (block-bootstrap 95% interval "
        f"{m['ci95_low']:+.3%} to {m['ci95_high']:+.3%}), robust to 1.5x costs, beats the "
        "no-model baseline, consistent across periods."
    ]


# ============================================================
# FULL RESEARCH RUN
# ============================================================

def clean(obj):
    """Make nested data JSON-safe."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return _num(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    return obj


def split_periods(oos):
    """Chronological split with forward-label overlap purged at each boundary."""
    global PURGED_BOUNDARY_SAMPLES
    n = len(oos)
    i1 = int(n * DEV_FRACTION)
    i2 = int(n * (DEV_FRACTION + SELECTION_FRACTION))
    dev_raw, sel_raw, fin = oos.iloc[:i1], oos.iloc[i1:i2], oos.iloc[i2:]

    def purge(left, right):
        if left.empty or right.empty:
            return left.copy()
        boundary = right.index[0]
        exits = left.index + pd.Timedelta(hours=LABEL_FORWARD_BARS)
        return left.loc[np.asarray(exits < boundary)]

    dev = purge(dev_raw, sel_raw)
    sel = purge(sel_raw, fin)
    PURGED_BOUNDARY_SAMPLES = {
        "development": len(dev_raw) - len(dev),
        "selection": len(sel_raw) - len(sel),
    }
    return dev, sel, fin


def run_research(bars):
    ds = make_dataset(bars)
    oos = walk_forward(ds)

    report = {
        "config_hash": model_config_hash(),
        "n_bars": int(len(bars)),
        "gap_bars": int(bars["_gap"].fillna(True).astype(bool).sum()) if "_gap" in bars.columns else 0,
        "valid_feature_rows": int(_clean_features(ds).notna().all(axis=1).sum()),
        "data_start": bars.index[0].isoformat(),
        "data_end": bars.index[-1].isoformat(),
        "round_trip_cost_pct": ROUND_TRIP_COST * 100,
        "embargo_bars": EMBARGO,
        "research_version": V12_VERSION,\n        "purged_boundary_samples": dict(PURGED_BOUNDARY_SAMPLES),
        "bootstrap_method": "calendar-time moving-block; hourly bins; non-circular",
        "split_policy": "chronological with LABEL_FORWARD_BARS outcome purge",
        "simulation_spacing": "re-entry at prior exit open boundary",
    }

    if len(oos) < 400:
        report.update({
            "verdict": "INCONCLUSIVE",
            "buy_edge": None,
            "reasons": ["Not enough history for walk-forward validation."],\n            "holdout_status": "UNAVAILABLE",
        })
        return clean(report)

    dev, sel, fin = split_periods(oos)

    edge, table, sel_naive = select_threshold(sel)
    verdict, reasons = final_verdict(dev, fin, edge)

    def period_block(p, e):
        return {
            "start": p.index[0].isoformat(),
            "end": p.index[-1].isoformat(),
            "predictions": prediction_metrics(p, e),
            "buy_and_hold": buy_and_hold(p),
            "no_model_expectancy": naive_expectancy(p),
            "trades_at_chosen_edge": evaluate_edge(p, e) if e is not None else None,
        }

    report.update({
        "verdict": verdict,
        "reasons": reasons,
        "buy_edge": edge,
        "n_folds": int(oos["fold"].nunique()),
        "development": period_block(dev, edge),
        "selection": {**period_block(sel, edge), "threshold_table": table, "no_model_expectancy": sel_naive},
        "final_test": period_block(fin, edge),
    })

    final = report.get("final_test")
    cutoff = pd.Timestamp("2026-12-20T00:00:00Z")
    if final and final.get("start"):
        final_start = pd.Timestamp(final["start"])
        report["holdout_status"] = "UNSEEN_CANDIDATE" if final_start > cutoff else "CONTAMINATED"
        report["holdout_cutoff_utc"] = cutoff.isoformat()
        if final_start <= cutoff:
            report.setdefault("reasons", []).append(
                "Final-test data begins on or before the V12 fresh-data cutoff "
                f"({cutoff.isoformat()}); previously inspected historical prices "
                "cannot be reused as a pristine final holdout."
            )
            if report.get("verdict") == "EDGE_LIKELY":
                report["verdict"] = "INCONCLUSIVE"
    else:
        report["holdout_status"] = "UNAVAILABLE"

    return clean(report)


# ============================================================
# SYNTHETIC DATA (for tests and demos only)
# ============================================================

def synthetic_bars(n=12000, edge=False, seed=0, start="2024-01-01"):
    """
    edge=False: pure random walk (no edge exists by construction).
    edge=True : hourly returns are strongly autocorrelated (unrealistically so),
                which gives the validator something real to find in tests.
    """
    rng = np.random.default_rng(seed)
    sd = 0.007 if edge else 0.0045
    noise = rng.standard_t(df=5, size=n) * sd

    if edge:
        r = np.zeros(n)
        for i in range(1, n):
            r[i] = 0.7 * r[i - 1] + noise[i]
    else:
        r = noise

    close = 30000 * np.exp(np.cumsum(r))
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - spread)
    volume = rng.lognormal(3, 0.5, n)

    idx = pd.date_range(start, periods=n, freq="h", tz="UTC")

    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )
