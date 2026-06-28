import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from entities.drone import poisson_packet_rate
from utils import config


class TrafficLoadTests(unittest.TestCase):
    def test_poisson_packet_rate_scales_with_load_factor(self):
        previous = config.TRAFFIC_LOAD_FACTOR
        try:
            config.TRAFFIC_LOAD_FACTOR = 0.5
            self.assertAlmostEqual(poisson_packet_rate(), 2.5)
            config.TRAFFIC_LOAD_FACTOR = 1.0
            self.assertAlmostEqual(poisson_packet_rate(), 5.0)
            config.TRAFFIC_LOAD_FACTOR = 2.0
            self.assertAlmostEqual(poisson_packet_rate(), 10.0)
        finally:
            config.TRAFFIC_LOAD_FACTOR = previous

    def test_poisson_packet_rate_uses_minimum_positive_factor(self):
        previous = config.TRAFFIC_LOAD_FACTOR
        try:
            config.TRAFFIC_LOAD_FACTOR = 0.0
            self.assertGreater(poisson_packet_rate(), 0.0)
        finally:
            config.TRAFFIC_LOAD_FACTOR = previous


if __name__ == "__main__":
    unittest.main()
