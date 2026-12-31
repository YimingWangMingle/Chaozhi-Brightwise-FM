"""Check published comparison scores against the frozen acceptance report, without a GPU."""
import json
from pathlib import Path
import unittest

from get_ett import HASHES
from get_simons_297m import REV, SHA


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        docs = Path(__file__).resolve().parents[1] / "docs"
        cls.stats = json.loads((docs / "comparison.json").read_text())
        cls.acceptance = json.loads((docs / "evaluation.json").read_text())
        cls.bw = cls.stats["models"]["BrightWise-100M"]
        cls.ref = cls.stats["models"]["Simons-297M"]

    def test_identity(self):
        self.assertEqual(self.bw["weights_sha256"], self.acceptance["weights_sha256"])
        self.assertEqual(self.bw["config_sha256"], self.acceptance["config_sha256"])
        self.assertEqual(self.ref["weights_sha256"], SHA)
        self.assertEqual(self.stats["reference_revision"], REV)
        self.assertEqual(self.stats["ett_sha256"], HASHES)
        self.assertEqual(self.stats["corpus_sha256"], self.acceptance["corpus_sha256"])

    def test_original_uci_replay(self):
        for name, measured in self.acceptance["datasets"].items():
            self.assertEqual(self.bw["datasets"][name], measured)

    def test_paired_results(self):
        for group, expected in (("UCI", 1923), ("ETT", 2100)):
            names = self.stats["groups"][group]
            summary = self.stats["summary"][group]
            self.assertEqual(len(names), 4)
            self.assertEqual(summary["windows"], expected)
            means = {}
            for name in names:
                for field in ("series_windows", "history", "horizon", "persistence_mae"):
                    self.assertEqual(self.bw["datasets"][name][field], self.ref["datasets"][name][field])
            for model, report in self.stats["models"].items():
                rows = [report["datasets"][name] for name in names]
                self.assertEqual(sum(r["series_windows"] for r in rows), expected)
                means[model] = sum(r["mae"] / r["persistence_mae"] for r in rows) / len(rows)
                self.assertAlmostEqual(means[model], summary["macro_relative_mae"][model])
            delta = 100 * (means["BrightWise-100M"] / means["Simons-297M"] - 1)
            self.assertAlmostEqual(delta, summary["brightwise_change_pct"])
