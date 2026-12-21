"""
V12 research-quality overlay.

Keeps the V11/V8 implementation available for comparison while routing V12
research, preflight and bot config hashes through corrected statistical rules.
No broker code or live-order functionality is added here.
"""
import hashlib
import math

import numpy as np
import pandas as pd

import v8_validation as _base

__all__ = [name for name in dir(_base) if not name.startswith("_")]
globals().update({name: getattr(_base, name) for name in __all__})

V12_VERSION = "v12-calendar-time-bootstrap-purged-splits-exit-boundary-v1"
HISTORICAL_HOLDOUT_CUTOFF = "2026-12-20T00:00:00Z"

# A training label from signal T-1 exits at T+3. The first test signal must
# therefore begin no earlier than T+4 to avoid sharing that boundary outcome.
_base.EMBARGO = _base.LABEL_FORWARD_BARS
EMBARGO = _base.EMBARGO


def walk_forward(ds, min_train=_base.MIN_TRAIN_BARS,
                 test_size=_base.TEST_BARS, embargo=_base.LABEL_FORWARD_BARS):
    """Expanding walk-forward with a full label-horizon purge before each test block."""
    embargo = max(int(embargo), _base.LABEL_FORWARD_BARS)
    X = _base._clean_features(ds)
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
        if len(ytr) >= _base.MIN_TRAIN_SAMPLES and ytr.nunique() == 2 and test_ok.any():
            model = _base.fit_model(Xtr, ytr)
            Xte = X.iloc[t0:t1][test_ok]
            frame = ds.iloc[t0:t1].loc[
                Xte.index, ["close", "future_return", "target", "trend_up", "rsi", "atr_pct"]
            ].copy()
            frame["prob"] = _base._p_positive(model, Xte)
            frame["base_rate"] = float(ytr.mean())
            frame["fold"] = fold
            frame["train_end"] = ds.index[T - 1]
            parts.append(frame)
            fold += 1
        T += test_size
    return pd.concat(parts) if parts else pd.DataFrame()

_original_model_config_hash = _base.model_config_hash
_original_trade_metrics = _base.trade_metrics
_LAST_PURGE_COUNTS = {"development": 0, "selection": 0}


def model_config_hash():
    """Distinct hash: a V11/V8 validation report cannot unlock the V12 bot."""
    payload = f"{_original_model_config_hash()}|{V12_VERSION}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def simulate_trades(period, mask, cost_mult=1.0):
    """
    Sequential fixed-horizon trades.

    Signal at t enters at open[t+1] and exits at open[t+4].
    A signal at t+3 enters at that same open[t+4], exactly when the prior
    position exits, so the next eligible signal is t+3, not t+4.
    """
    cand = period[mask & period["future_return"].notna()]
    exit_delay = pd.Timedelta(hours=_base.LABEL_FORWARD_BARS)
    signal_spacing = pd.Timedelta(hours=_base.PREDICTION_HORIZON)
    rows = []
    free_signal_at = None
    for t, r in cand.iterrows():
        if free_signal_at is not None and t < free_signal_at:
            continue
        rows.append((
            t + exit_delay,
            float(r["future_return"]) - _base.ROUND_TRIP_COST * cost_mult,
        ))
        free_signal_at = t + signal_spacing
    return pd.DataFrame(rows, columns=["exit_time", "net_return"])


def _moving_block_ci(values, n_boot, seed, level, block_length):
    """Non-circular moving-block bootstrap for legacy array-only calls."""
    r = np.asarray(values, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 5:
        return None, None, None
    if block_length is None:
        block_length = max(2, int(round(n ** (1 / 3))))
    block_length = max(1, min(int(block_length), max(1, n // 2)))
    if n < block_length:
        block_length = n
    rng = np.random.default_rng(seed)
    starts_max = n - block_length
    blocks_needed = int(math.ceil(n / block_length))
    starts = rng.integers(0, starts_max + 1, size=(n_boot, blocks_needed))
    offsets = np.arange(block_length)
    idx = (starts[..., None] + offsets).reshape(n_boot, -1)[:, :n]
    means = r[idx].mean(axis=1)
    lo, hi = np.percentile(means, [(1-level)/2*100, (1+level)/2*100])
    return float(lo), float(hi), float((means <= 0).mean())


def bootstrap_mean_ci(returns, n_boot=4000, seed=12345, level=0.95,
                      block_length=None, exit_times=None):
    """
    Calendar-time moving-block bootstrap for production trade metrics.

    Hourly bins with no trades are retained. Each resample samples contiguous
    calendar blocks and estimates total net return / number of trades, so quiet
    periods and clusters remain represented. Blocks never wrap the end of the
    sample back to its beginning. Array-only calls use a non-circular moving
    block bootstrap for backward compatibility.
    """
    r = np.asarray(returns, dtype=float)
    finite = np.isfinite(r)
    r = r[finite]
    if len(r) < 5:
        return None, None, None
    if exit_times is None:
        return _moving_block_ci(r, n_boot, seed, level, block_length)

    times = pd.to_datetime(pd.Series(exit_times).iloc[np.flatnonzero(finite)],
                           utc=True, errors="coerce")
    valid = times.notna().to_numpy()
    r = r[valid]
    times = times[valid]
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
    block_length = min(int(block_length), max(1, n_hours // 2))
    block_length = max(1, block_length)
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
        idx = (starts[..., None] + offsets).reshape(batch, -1)[:, :n_hours]
        total = sums[idx].sum(axis=1)
        number = counts[idx].sum(axis=1)
        estimates.extend((total[number > 0] / number[number > 0]).tolist())
        attempts += batch

    if len(estimates) < max(100, n_boot // 2):
        return None, None, None
    means = np.asarray(estimates[:n_boot], dtype=float)
    lo, hi = np.percentile(means, [(1-level)/2*100, (1+level)/2*100])
    return float(lo), float(hi), float((means <= 0).mean())


def trade_metrics(trades):
    """Base metrics with confidence intervals resampled in calendar time."""
    original = _base.bootstrap_mean_ci
    try:
        _base.bootstrap_mean_ci = lambda values, **kw: bootstrap_mean_ci(
            values, exit_times=trades["exit_time"], **kw
        )
        return _original_trade_metrics(trades)
    finally:
        _base.bootstrap_mean_ci = original


def split_periods(oos):
    """
    Chronological split with label-overlap purging at both boundaries.

    A sample in the left partition is removed when its label exit open is at
    or after the next partition's first signal timestamp.
    """
    n = len(oos)
    i1 = int(n * _base.DEV_FRACTION)
    i2 = int(n * (_base.DEV_FRACTION + _base.SELECTION_FRACTION))
    dev_raw, sel_raw, fin = oos.iloc[:i1], oos.iloc[i1:i2], oos.iloc[i2:]

    def purge(left, right):
        if left.empty or right.empty:
            return left.copy()
        boundary = right.index[0]
        exits = left.index + pd.Timedelta(hours=_base.LABEL_FORWARD_BARS)
        return left.loc[np.asarray(exits < boundary)]

    dev = purge(dev_raw, sel_raw)
    sel = purge(sel_raw, fin)
    _LAST_PURGE_COUNTS["development"] = len(dev_raw) - len(dev)
    _LAST_PURGE_COUNTS["selection"] = len(sel_raw) - len(sel)
    return dev, sel, fin


_original_run_research = _base.run_research


def run_research(bars):
    """Run the established pipeline with V12 split/bootstrap/simulation rules."""
    _LAST_PURGE_COUNTS.update({"development": 0, "selection": 0})
    report = _original_run_research(bars)
    report["research_version"] = V12_VERSION
    report["purged_boundary_samples"] = dict(_LAST_PURGE_COUNTS)
    report["bootstrap_method"] = "calendar-time moving-block; hourly bins; non-circular"
    report["split_policy"] = "chronological with LABEL_FORWARD_BARS outcome purge"
    report["simulation_spacing"] = "re-entry at prior exit open boundary"
    final = report.get("final_test")
    if final and final.get("start"):
        pristine_after = pd.Timestamp(HISTORICAL_HOLDOUT_CUTOFF)
        final_start = pd.Timestamp(final["start"])
        report["holdout_status"] = (
            "UNSEEN_CANDIDATE" if final_start > pristine_after else "CONTAMINATED"
        )
        report["holdout_cutoff_utc"] = HISTORICAL_HOLDOUT_CUTOFF
        if final_start <= pristine_after:
            reason = (
                "Final-test data begins on or before the V12 fresh-data cutoff "
                f"({HISTORICAL_HOLDOUT_CUTOFF}). Previously inspected historical "
                "prices cannot be reused as a pristine final holdout."
            )
            report.setdefault("reasons", []).append(reason)
            if report.get("verdict") == "EDGE_LIKELY":
                report["verdict"] = "INCONCLUSIVE"
    else:
        report["holdout_status"] = "UNAVAILABLE"
    return _base.clean(report)


# Patch shared module globals so evaluate_edge and final_verdict use V12.
_base.model_config_hash = model_config_hash
_base.walk_forward = walk_forward
_base.simulate_trades = simulate_trades
_base.bootstrap_mean_ci = bootstrap_mean_ci
_base.trade_metrics = trade_metrics
_base.split_periods = split_periods
_base.run_research = run_research

globals().update({name: getattr(_base, name) for name in __all__})
model_config_hash = _base.model_config_hash
walk_forward = _base.walk_forward
simulate_trades = _base.simulate_trades
bootstrap_mean_ci = _base.bootstrap_mean_ci
trade_metrics = _base.trade_metrics
split_periods = _base.split_periods
run_research = _base.run_research
