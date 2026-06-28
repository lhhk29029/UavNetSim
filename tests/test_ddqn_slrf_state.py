import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from routing.slrf.ddqn_state import build_ddqn_state


class DummyMetrics:
    def get_link_success_rate(self, src_id, dst_id, default=0.6):
        return 0.75 if dst_id == 1 else default


class DdqnSlrfStateTests(unittest.TestCase):
    def test_state_has_fixed_dimension_and_action_mask(self):
        drones = [
            SimpleNamespace(identifier=0, coords=[0, 0, 50], transmitting_queue=SimpleNamespace(qsize=lambda: 0), max_queue_size=10),
            SimpleNamespace(identifier=1, coords=[80, 0, 50], transmitting_queue=SimpleNamespace(qsize=lambda: 2), max_queue_size=10),
            SimpleNamespace(identifier=2, coords=[500, 0, 50], transmitting_queue=SimpleNamespace(qsize=lambda: 1), max_queue_size=10),
        ]
        simulator = SimpleNamespace(
            drones=drones,
            obstacles=[],
            dynamic_link_obstruction=None,
            metrics=DummyMetrics(),
            env=SimpleNamespace(now=0),
        )
        packet = SimpleNamespace(dst_drone=drones[2], intermediate_drones=[])

        state, candidates, mask = build_ddqn_state(simulator, drones[0], packet, top_k=4)

        self.assertEqual(len(state), 4 * 6 + 1)
        self.assertEqual([drone.identifier if drone else None for drone in candidates], [1, None, None, None])
        self.assertEqual(mask, [True, False, False, False])
        self.assertAlmostEqual(state[5], 0.75)

    def test_visited_candidates_are_masked(self):
        drones = [
            SimpleNamespace(identifier=0, coords=[0, 0, 50], transmitting_queue=SimpleNamespace(qsize=lambda: 0), max_queue_size=10),
            SimpleNamespace(identifier=1, coords=[80, 0, 50], transmitting_queue=SimpleNamespace(qsize=lambda: 0), max_queue_size=10),
            SimpleNamespace(identifier=2, coords=[120, 0, 50], transmitting_queue=SimpleNamespace(qsize=lambda: 0), max_queue_size=10),
        ]
        simulator = SimpleNamespace(
            drones=drones,
            obstacles=[],
            dynamic_link_obstruction=None,
            metrics=DummyMetrics(),
            env=SimpleNamespace(now=0),
        )
        packet = SimpleNamespace(dst_drone=drones[2], intermediate_drones=[1])

        _, candidates, mask = build_ddqn_state(simulator, drones[0], packet, top_k=3)

        self.assertEqual([drone.identifier if drone else None for drone in candidates], [2, None, None])
        self.assertEqual(mask, [True, False, False])


if __name__ == "__main__":
    unittest.main()
