import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from routing.slrf.control_info import is_control_info_unavailable
from utils import config


class ControlInfoAvailabilityTests(unittest.TestCase):
    def test_zero_ratio_keeps_control_info_available(self):
        previous = config.CONTROL_INFO_UNAVAILABLE_RATIO
        try:
            config.CONTROL_INFO_UNAVAILABLE_RATIO = 0.0
            simulator = SimpleNamespace(env=SimpleNamespace(now=0), seed=2025)
            self.assertFalse(is_control_info_unavailable(simulator, 1, 2))
        finally:
            config.CONTROL_INFO_UNAVAILABLE_RATIO = previous

    def test_full_ratio_makes_control_info_unavailable(self):
        previous = config.CONTROL_INFO_UNAVAILABLE_RATIO
        try:
            config.CONTROL_INFO_UNAVAILABLE_RATIO = 1.0
            simulator = SimpleNamespace(env=SimpleNamespace(now=0), seed=2025)
            self.assertTrue(is_control_info_unavailable(simulator, 1, 2))
        finally:
            config.CONTROL_INFO_UNAVAILABLE_RATIO = previous


if __name__ == "__main__":
    unittest.main()
