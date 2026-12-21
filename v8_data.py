"""
Market data for V8 (hourly BTC/USD bars).

Alpaca skips hours with no trades, so the raw series can have gaps. Every indicator
and label in V8 counts ROWS as hours, so bars are regularized to a gap-free hourly
grid (gap hours repeat the previous close with zero volume).
"""
from datetime import datetime, timedelta, timezone

import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]


class DataError(Exception):
    pass


def regularize_hourly(df):
    """Build a continuous hourly index while explicitly flagging fabricated gap bars.

    A missing API bar is not the same thing as a genuine zero-volume bar. Alpaca's
    crypto feed can return a zero-volume bar with quote-midpoint prices when no
    trades occur. A completely absent timestamp is therefore treated as missing
    data, forward-filled only to preserve the hourly index, and marked `_gap` so
    research never trains on features/labels contaminated by that fill.
    """
    if df is None:
        return None
    if len(df) == 0:
        out = df.copy()
        out["_gap"] = pd.Series(dtype=bool)
        return out

    df = df[~df.index.duplicated(keep="last")].sort_index()
    full = pd.date_range(df.index[0], df.index[-1], freq="h")
    missing = ~full.isin(df.index)
    df = df.reindex(full)
    df["_gap"] = missing

    df["close"] = df["close"].ffill()
    for col in ("open", "high", "low"):
        df[col] = df[col].fillna(df["close"])
    df["volume"] = df["volume"].fillna(0.0)

    return df[COLUMNS + ["_gap"]]


def load_csv(path):
    df = pd.read_csv(path)

    time_col = "timestamp" if "timestamp" in df.columns else df.columns[0]
    df[time_col] = pd.to_datetime(df[time_col], utc=True)
    df = df.set_index(time_col).sort_index()

    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"CSV is missing columns: {missing}")

    return regularize_hourly(df[COLUMNS].astype(float))


class AlpacaData:
    """Public crypto data. No API keys are required for historical crypto bars."""

    def __init__(self, symbol="BTC/USD", days=730, client=None):
        if client is None:
            from alpaca.data.historical import CryptoHistoricalDataClient
            client = CryptoHistoricalDataClient()

        self.client = client
        self.symbol = symbol
        self.days = days
        self._cache = None

    def _fetch(self, start, end):
        from alpaca.data.requests import CryptoBarsRequest
        from alpaca.data.timeframe import TimeFrame

        try:
            request = CryptoBarsRequest(
                symbol_or_symbols=self.symbol, timeframe=TimeFrame.Hour,
                start=start, end=end,
            )
            df = self.client.get_crypto_bars(request).df
        except Exception as exc:
            raise DataError(f"Could not download bars: {exc}") from exc

        if df is None or len(df) == 0:
            return pd.DataFrame(columns=COLUMNS)

        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(self.symbol, level=0)

        df = df.sort_index()

        # Drop the hour that is still in progress.
        now = datetime.now(timezone.utc)
        df = df[df.index + pd.Timedelta(hours=1) <= now]

        return df[COLUMNS].dropna()

    def latest_bar_time(self):
        now = datetime.now(timezone.utc)
        df = self._fetch(now - timedelta(hours=8), now)
        return df.index[-1] if len(df) else None

    def history(self):
        now = datetime.now(timezone.utc)

        if self._cache is None:
            raw = self._fetch(now - timedelta(days=self.days), now)
        else:
            last = self._cache.index[-1]
            fresh = self._fetch(last - timedelta(hours=3), now)
            # Strip _gap before concat so regularize_hourly recomputes cleanly
            base = self._cache[COLUMNS]
            raw = pd.concat([base, fresh])

        if len(raw) == 0:
            raise DataError("No bars returned")

        raw = raw[~raw.index.duplicated(keep="last")].sort_index()
        raw = raw[raw.index >= now - timedelta(days=self.days)]

        self._cache = regularize_hourly(raw)
        return self._cache.copy()
