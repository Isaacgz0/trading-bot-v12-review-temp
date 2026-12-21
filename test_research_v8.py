"""
Run:  python -m unittest test_research_v8 -v
"""
import json
import logging
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import research_v8 as R
import v8_validation as V
from bot_v8 import Bot, BotConfig, Paths
from v8_sim_broker import FakeClock, SimBroker

logging.disable(logging.CRITICAL)


def args(tmp, **kw):
    base = dict(dir=tmp, days=730, csv=None, synthetic=None, seed=1)
    base.update(kw)
    return Namespace(**base)


class TestResearch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_overlap_fraction(self):
        self.assertAlmostEqual(R.overlap_fraction("2024-01-01", "2024-01-11", "2024-01-01", "2024-01-11"), 1.0)
        self.assertAlmostEqual(R.overlap_fraction("2024-01-01", "2024-01-11", "2024-01-06", "2024-01-16"), 0.5)
        self.assertEqual(R.overlap_fraction("2024-01-01", "2024-01-11", "2024-02-01", "2024-02-11"), 0.0)

    def test_synthetic_runs_write_a_separate_file_and_never_touch_history(self):
        report, path = R.run(args(self.tmp.name, synthetic="edge"))

        self.assertEqual(path.name, "edge_report_SYNTHETIC.json")
        self.assertEqual(report["source"], "synthetic")
        self.assertFalse((self.dir / "edge_report.json").exists())
        self.assertFalse((self.dir / "research_history.json").exists())

    def test_a_synthetic_report_can_never_unlock_the_bot(self):
        report, path = R.run(args(self.tmp.name, synthetic="edge"))
        self.assertEqual(report["verdict"], "EDGE_LIKELY")        # the demo "finds" an edge...

        (self.dir / "edge_report.json").write_text(path.read_text())   # ...someone copies it over

        clock = FakeClock()
        bot = Bot(SimBroker(clock=clock), None, Paths(self.tmp.name), BotConfig(), clock)
        allowed, _, _, note = bot.entry_decision()

        self.assertFalse(allowed)
        self.assertIn("real market data", note)

    def test_the_final_test_can_only_be_looked_at_a_few_times(self):
        import pandas as pd
        from v8_data import regularize_hourly

        csv_path = self.dir / "bars.csv"
        bars = V.synthetic_bars(n=12000, edge=True, seed=1)
        bars.to_csv(csv_path, index_label="timestamp")

        verdicts = []
        for i in range(R.MAX_FINAL_LOOKS + 1):
            report, _ = R.run(args(self.tmp.name, csv=str(csv_path)))
            verdicts.append((report["verdict"], report["final_test_looks"]))

        self.assertEqual([v for v, _ in verdicts[:R.MAX_FINAL_LOOKS]], ["EDGE_LIKELY"] * R.MAX_FINAL_LOOKS)
        self.assertEqual([n for _, n in verdicts], [1, 2, 3, 4])
        self.assertEqual(verdicts[-1][0], "INCONCLUSIVE", "4th look at the same exam must not count")

        history = json.loads((self.dir / "research_history.json").read_text())
        self.assertEqual(len(history), R.MAX_FINAL_LOOKS + 1)

    def test_summary_is_readable_and_mentions_the_verdict(self):
        report, _ = R.run(args(self.tmp.name, synthetic="noedge"))
        text = R.format_summary(report)

        self.assertIn("VERDICT", text)
        self.assertIn("THRESHOLD SELECTION", text)
        self.assertIn("FINAL TEST", text)
        self.assertNotEqual(report["verdict"], "EDGE_LIKELY")


if __name__ == "__main__":
    unittest.main()
