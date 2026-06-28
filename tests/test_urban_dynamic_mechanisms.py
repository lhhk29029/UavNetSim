import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scenario.urban_delivery import DynamicLinkObstruction, select_hotspot_destination
from simulator.metrics import Metrics
from utils import config


class UrbanDynamicMechanismTests(unittest.TestCase):
    def test_hotspot_destination_selector_biases_toward_available_hotspots(self):
        rng = random.Random(7)
        destinations = [
            select_hotspot_destination(
                rng=rng,
                src_id=4,
                n_drones=10,
                hotspot_ids=[1, 2, 4],
                hotspot_probability=1.0,
            )
            for _ in range(20)
        ]

        self.assertTrue(set(destinations).issubset({1, 2}))
        self.assertNotIn(4, destinations)

    def test_dynamic_link_obstruction_is_deterministic_for_same_slot(self):
        obstruction = DynamicLinkObstruction(
            seed=2025,
            interval_us=1000,
            duration_us=800,
            link_probability=1.0,
            extra_loss_db=12,
        )

        self.assertEqual(obstruction.extra_loss_db(1, 3, 100), 12)
        self.assertEqual(obstruction.extra_loss_db(3, 1, 100), 12)
        self.assertEqual(obstruction.extra_loss_db(1, 3, 900), 0)
        self.assertEqual(obstruction.extra_loss_db(1, 3, 1100), 12)

    def test_dsdv_stale_config_values_are_exposed(self):
        self.assertGreaterEqual(config.DSDV_STALE_HELLO_INTERVAL, 1.5 * 1e6)
        self.assertGreaterEqual(config.DSDV_STALE_ENTRY_LIFETIME, 5.0 * 1e6)
        self.assertEqual(config.DSDV_STALE_ACCEPT_INTERVAL, 0)
        self.assertTrue(config.DSDV_STALE_DISABLE_IMMEDIATE_UPDATE)

    def test_control_overhead_budget_suppresses_excess_control_packets(self):
        class Env:
            now = 0

        class Simulator:
            env = Env()

        previous = (
            config.ENABLE_CONTROL_OVERHEAD_LIMIT,
            config.CONTROL_PACKET_BUDGET_PER_WINDOW,
            config.CONTROL_PACKET_BUDGET_WINDOW,
        )
        config.ENABLE_CONTROL_OVERHEAD_LIMIT = True
        config.CONTROL_PACKET_BUDGET_PER_WINDOW = 2
        config.CONTROL_PACKET_BUDGET_WINDOW = 1000
        try:
            metrics = Metrics(Simulator())

            self.assertTrue(metrics.try_record_control_packet())
            self.assertTrue(metrics.try_record_control_packet())
            self.assertFalse(metrics.try_record_control_packet())
            self.assertEqual(metrics.control_packet_num, 2)
            self.assertEqual(metrics.control_packet_suppressed_num, 1)

            Simulator.env.now = 1001
            self.assertTrue(metrics.try_record_control_packet())
            self.assertEqual(metrics.control_packet_num, 3)
        finally:
            (
                config.ENABLE_CONTROL_OVERHEAD_LIMIT,
                config.CONTROL_PACKET_BUDGET_PER_WINDOW,
                config.CONTROL_PACKET_BUDGET_WINDOW,
            ) = previous


if __name__ == "__main__":
    unittest.main()
