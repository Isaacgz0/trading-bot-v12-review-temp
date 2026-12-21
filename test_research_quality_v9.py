import unittest

import numpy as np

import v8_validation as V
from v8_data import regularize_hourly


class TestResearchQualityV9(unittest.TestCase):
    def test_missing_hour_is_flagged_and_never_used_for_nearby_samples(self):
        bars = V.synthetic_bars(n=120, edge=False, seed=7)
        missing_time = bars.index[60]
        regular = regularize_hourly(bars.drop(index=missing_time))
        ds = V.make_dataset(regular)

        self.assertTrue(bool(regular.loc[missing_time, "_gap"]))
        self.assertFalse(bool(ds.loc[missing_time, "data_valid"]))
        self.assertFalse(bool(ds.loc[bars.index[59], "data_valid"]))
        self.assertFalse(bool(ds.loc[bars.index[60 + V.SLOW - 1], "data_valid"]))
        self.assertTrue(bool(ds.loc[bars.index[60 + V.SLOW], "data_valid"]))

    def test_gap_free_bars_do_not_get_marked_as_data_gaps(self):
        bars = V.synthetic_bars(n=120, edge=False, seed=8)
        regular = regularize_hourly(bars)
        ds = V.make_dataset(regular)
        self.assertEqual(int(regular["_gap"].sum()), 0)
        self.assertTrue(bool(ds["data_valid"].all()))

    def test_block_bootstrap_is_deterministic_and_requires_enough_trades(self):
        rng = np.random.default_rng(9)
        returns = rng.normal(0.01, 0.02, 100)
        a = V.bootstrap_mean_ci(returns, seed=123)
        b = V.bootstrap_mean_ci(returns, seed=123)
        self.assertEqual(a, b)
        self.assertEqual(V.bootstrap_mean_ci([0.01, 0.02]), (None, None, None))
        self.assertEqual(len(a), 3)

    def test_no_edge_synthetic_data_does_not_magically_pass(self):
        report = V.run_research(V.synthetic_bars(n=12000, edge=False, seed=12))
        self.assertNotEqual(report["verdict"], "EDGE_LIKELY")


if __name__ == "__main__":
    unittest.main()
