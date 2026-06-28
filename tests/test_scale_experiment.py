import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.evaluate_scale_comparison import apply_network_size
from utils import config


class ScaleExperimentTests(unittest.TestCase):
    def test_apply_network_size_updates_ttl_consistently(self):
        previous = (config.NUMBER_OF_DRONES, config.MAX_TTL)
        try:
            apply_network_size(40)
            self.assertEqual(config.NUMBER_OF_DRONES, 40)
            self.assertEqual(config.MAX_TTL, 41)
        finally:
            config.NUMBER_OF_DRONES, config.MAX_TTL = previous

    def test_apply_network_size_rejects_too_small_network(self):
        with self.assertRaises(ValueError):
            apply_network_size(1)


if __name__ == "__main__":
    unittest.main()
