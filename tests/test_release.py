"""Exercise publication gates offline using tiny non-model fixtures."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from brightwise import publish


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in publish.FILES:
            (self.root/name).write_text(name)
        self.stats = {
            "name": "BrightWise-100M", "parameters": 100082976, "accepted": True, "smoke": False,
            "macro_relative_mae": .75,
            "datasets": {k: dict(absolute_error=.75, mae=.75, persistence_mae=1,
                                 relative_mae=.75, series_windows=n, horizon=144)
                         for k, n in {"322":320, "374":14, "447":1547, "849":42}.items()},
            "stages": {name: dict(final_step=n, config_sha256=publish.sha(
                publish.CODE/"configs"/f"stage{name}.yaml")) for name,n in publish.GOALS.items()},
            "weights_sha256": publish.sha(self.root/"model.safetensors"),
            "config_sha256": publish.sha(self.root/"config.json"),
            "corpus_sha256": publish.sha(self.root/"corpus.json"),
        }

    def validate(self):
        (self.root/"evaluation.json").write_text(json.dumps(self.stats))
        return publish.validate(self.root)

    def test_score_and_card(self):
        self.assertIn("0.7500", publish.card("test/BrightWise-100M", self.validate()))

    def test_smoke_rejected(self):
        self.stats["smoke"] = True
        self.assertRaises(ValueError, self.validate)

    def test_failed_baseline(self):
        for r in self.stats["datasets"].values():
            r["mae"] = r["relative_mae"] = 1.0
        self.stats["macro_relative_mae"] = 1.0
        self.assertRaises(ValueError, self.validate)

    def test_bad_score(self):
        self.stats["datasets"]["849"]["mae"] = float("nan")
        self.assertRaises(ValueError, self.validate)

    def test_empty_window(self):
        self.stats["datasets"]["447"]["series_windows"] = 0
        self.assertRaises(ValueError, self.validate)

    def test_incomplete_training(self):
        self.stats["stages"]["3"]["final_step"] -= 1
        self.assertRaises(ValueError, self.validate)

    def test_tamper(self):
        (self.root/"model.safetensors").write_bytes(b"changed")
        self.assertRaises(ValueError, self.validate)


if __name__ == "__main__":
    unittest.main()
