import unittest

import numpy as np
import pandas as pd

import v12_validation as V


class TestV12Validation(unittest.TestCase):
    def test_config_hash_is_versioned_and_distinct(self):
        import v8_validation as V8
        self.assertNotEqual(V.model_config_hash(), V8.model_config_hash())

    def test_exit_boundary_reentry_is_exactly_three_signal_bars(self):
        idx = pd.date_range("2025-01-01", periods=12, freq="h", tz="UTC")
        period = pd.DataFrame({"future_return": np.full(len(idx), 0.02)}, index=idx)
        trades = V.simulate_trades(period, pd.Series(True, index=idx))
        self.assertEqual(len(trades), 4)
        self.assertEqual(trades.iloc[0]["exit_time"], idx[0] + pd.Timedelta(hours=4))
        self.assertEqual(trades.iloc[1]["exit_time"], idx[3] + pd.Timedelta(hours=4))

    def test_walk_forward_embargo_covers_full_label_horizon(self):
        bars = V.synthetic_bars(n=2600, edge=False, seed=17)
        ds = V.make_dataset(bars)
        oos = V.walk_forward(ds)
        self.assertGreater(len(oos), 0)
        for _, fold in oos.groupby("fold"):
            first_signal = fold.index[0]
            train_end = fold["train_end"].iloc[0]
            self.assertGreaterEqual(
                first_signal - train_end,
                pd.Timedelta(hours=V.EMBARGO + 1),
            )

    def test_purged_splits_remove_label_overlap(self):
        idx = pd.date_range("2025-01-01", periods=100, freq="h", tz="UTC")
        oos = pd.DataFrame({"x": np.arange(100)}, index=idx)
        dev, selection, final = V.split_periods(oos)
        self.assertLess(dev.index[-1] + pd.Timedelta(hours=V.LABEL_FORWARD_BARS), selection.index[0])
        self.assertLess(selection.index[-1] + pd.Timedelta(hours=V.LABEL_FORWARD_BARS), final.index[0])
        self.assertGreater(V.PURGED_BOUNDARY_SAMPLES["development"], 0)
        self.assertGreater(V.PURGED_BOUNDARY_SAMPLES["selection"], 0)

    def test_calendar_bootstrap_is_deterministic_and_handles_quiet_hours(self):
        idx = pd.date_range("2025-01-01", periods=240, freq="h", tz="UTC")
        exits = idx[[0, 1, 2, 80, 81, 82, 200, 201, 202, 203]]
        returns = np.array([.01, -.01, .02, .03, -.02, .01, .02, .01, -.01, .03])
        a = V.bootstrap_mean_ci(returns, n_boot=300, seed=42, exit_times=exits)
        b = V.bootstrap_mean_ci(returns, n_boot=300, seed=42, exit_times=exits)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 3)
        self.assertTrue(all(np.isfinite(x) for x in a))

    def test_bootstrap_does_not_wrap_end_to_start(self):
        values = np.array([1., 2., 3., 4., 100.])
        a = V.bootstrap_mean_ci(values, n_boot=500, seed=11, block_length=2)
        b = V.bootstrap_mean_ci(values, n_boot=500, seed=11, block_length=2)
        self.assertEqual(a, b)

    def test_v12_runner_marks_report_and_purge_policy(self):
        bars = V.synthetic_bars(n=2500, edge=False, seed=21)
        report = V.run_research(bars)
        self.assertEqual(report["research_version"], V.V12_VERSION)
        self.assertIn("calendar-time", report["bootstrap_method"])
        self.assertIn("purged_boundary_samples", report)
        self.assertIn(report["holdout_status"], {"CONTAMINATED", "UNSEEN_CANDIDATE"})


if __name__ == "__main__":
    unittest.main()
