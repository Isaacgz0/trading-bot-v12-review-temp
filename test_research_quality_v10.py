import sys
import tempfile
import types
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

import v8_validation as V


class TestResearchQualityV10(unittest.TestCase):
    def test_label_uses_next_open_not_signal_bar_close(self):
        idx = pd.date_range("2025-01-01", periods=80, freq="h", tz="UTC")
        close = np.full(80, 100.0)
        open_ = np.full(80, 100.0)
        close[10] = 200.0
        open_[11] = 100.0
        open_[11 + V.PREDICTION_HORIZON] = 99.0
        bars = pd.DataFrame({
            "open": open_, "high": np.maximum(open_, close),
            "low": np.minimum(open_, close), "close": close,
            "volume": np.ones(80),
        }, index=idx)
        ds = V.make_dataset(bars)
        expected = 99.0 / 100.0 - 1
        self.assertAlmostEqual(ds.iloc[10]["future_return"], expected, places=10)
        self.assertAlmostEqual(ds.iloc[10]["entry_open"], 100.0, places=10)
        self.assertAlmostEqual(ds.iloc[10]["exit_open"], 99.0, places=10)

    def test_missing_bar_inside_execution_window_invalidates_label(self):
        bars = V.synthetic_bars(n=100, edge=False, seed=33)
        missing = bars.index[60]
        from v8_data import regularize_hourly
        regular = regularize_hourly(bars.drop(index=missing))
        ds = V.make_dataset(regular)
        signal_idx = 60 - V.LABEL_FORWARD_BARS
        self.assertFalse(bool(ds.iloc[signal_idx]["data_valid"]))

    def test_simulate_trades_allows_exit_boundary_reentry(self):
        import v12_validation as V12
        idx = pd.date_range("2025-01-01", periods=20, freq="h", tz="UTC")
        period = pd.DataFrame({
            "future_return": np.full(20, 0.02),
        }, index=idx)
        mask = pd.Series(True, index=idx)
        trades = V12.simulate_trades(period, mask)
        # First signal at t=0 exits at t=4; next eligible signal is t=3 (exits at t=8).
        self.assertEqual(trades.iloc[0]["exit_time"], idx[0] + pd.Timedelta(hours=V.LABEL_FORWARD_BARS))
        self.assertEqual(trades.iloc[1]["exit_time"], idx[3] + pd.Timedelta(hours=V.LABEL_FORWARD_BARS))

    def test_positive_control_is_detectable(self):
        report = V.run_research(V.synthetic_bars(n=12000, edge=True, seed=7))
        self.assertEqual(report["verdict"], "EDGE_LIKELY")

    def test_no_edge_negative_control_multiple_seeds(self):
        for seed in range(5):
            with self.subTest(seed=seed):
                report = V.run_research(V.synthetic_bars(n=12000, edge=False, seed=seed))
                self.assertNotEqual(report["verdict"], "EDGE_LIKELY")

    def test_bot_score_pending_predictions_retains_immature_and_scores_matured(self):
        # Provide a minimal stub for v8_execution so bot_v8 can be tested standalone
        stub = types.ModuleType("v8_execution")
        stub.AlpacaBroker = object
        stub.BrokerError = Exception
        stub.ExecConfig = lambda **kw: kw
        class _DummyMgr:
            def __init__(self, *a, **kw):
                self.flags = {"position_mismatch": False, "untracked_orders": [], "uncertain_orders": False, "broker_uncertain": False, "position_uncertain": False}
                self.ledger = {"qty": 0.0, "avg_cost": 0.0}
            def flush_outbox(self): pass
        stub.ExecutionManager = _DummyMgr
        def _append_row(path, header, row):
            p = Path(path)
            if not p.exists():
                p.write_text(",".join(header) + "\n", encoding="utf-8")
            with p.open("a", encoding="utf-8") as f:
                f.write(",".join(map(str, row)) + "\n")
        stub._append_row = _append_row
        stub._file_has_key = lambda path, key: Path(path).exists() and key in Path(path).read_text(encoding="utf-8")
        original_execution = sys.modules.get("v8_execution")
        def restore_execution_module():
            if original_execution is None:
                sys.modules.pop("v8_execution", None)
            else:
                sys.modules["v8_execution"] = original_execution
        self.addCleanup(restore_execution_module)
        sys.modules["v8_execution"] = stub

        import bot_v8
        bars = V.synthetic_bars(n=60, edge=False, seed=1)
        ds = V.make_dataset(bars)

        with tempfile.TemporaryDirectory() as tmpdir:
            bot = bot_v8.Bot(broker=None, data=None, paths=bot_v8.Paths(tmpdir))
            matured_time = ds.index[40].isoformat()
            immature_time = ds.index[-1].isoformat()
            bot.state["pending_predictions"] = [
                {"bar_time": matured_time, "probability": 0.6, "base_rate": 0.4, "trend_up": True, "rsi": 55.0, "atr_pct": 0.01, "close": 30000.0},
                {"bar_time": immature_time, "probability": 0.65, "base_rate": 0.4, "trend_up": True, "rsi": 55.0, "atr_pct": 0.01, "close": 30100.0},
            ]
            bot.score_pending_predictions(ds)
            self.assertEqual(len(bot.state["pending_predictions"]), 1)
            self.assertEqual(bot.state["pending_predictions"][0]["bar_time"], immature_time)
            self.assertTrue((Path(tmpdir) / "predictions.csv").exists())


if __name__ == "__main__":
    unittest.main()
